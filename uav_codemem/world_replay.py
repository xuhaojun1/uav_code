"""Frozen sensor-log replay into typed code memory. No new sensing or motion."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .geometry import bbox_world_point, transform
from .store import EventStore
from .world_code import compile_world, load_world, run_world_program
from .world_memory import Observation, WorldMemory


def ingest_world_frame(memory, frame, base_dir=None, default_scene="scene-0"):
    """2D detection + sensor pose/depth -> metric observation, never VLM xyz."""
    timestamp = frame["timestamp"]
    available = frame.get("available_at", timestamp)
    scene = frame.get("scene_id", default_scene)
    frame_id = frame["frame_id"]
    source = frame.get("pose_source", "unknown")
    memory.add_note(
        note_id=f"frame:{scene}:{frame_id}",
        scene_id=scene,
        frame_id=frame_id,
        observed_at=timestamp,
        available_at=available,
        source=source,
        text=json.dumps(
            {
                "position": frame.get("position"),
                "detections": frame.get("detections", []),
                "note": "Camera journal; no observed object does not prove absence",
            },
            ensure_ascii=False,
        ),
    )
    rejected, entities, geometry_error = [], [], None
    try:
        camera = transform(frame["world_from_camera"])
        coordinate = frame.get("coordinate_frame")
        if coordinate is None:
            if source not in {"airsim_simulated_sensor", "synthetic_known_camera"}:
                raise ValueError("Unknown pose source needs an explicit coordinate_frame")
            coordinate = f"{scene}:ENU"
        intrinsics = np.asarray(frame["intrinsics"], dtype=float)
        depth = frame.get("depth_array")
        if depth is None:
            depth_path = Path(frame["depth"])
            if not depth_path.is_absolute() and base_dir:
                depth_path = Path(base_dir) / depth_path
            depth = np.load(depth_path, allow_pickle=False)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        geometry_error = str(exc)
    for index, detection in enumerate(frame.get("detections", [])[:30]):
        try:
            geometry, failure = {}, geometry_error
            if failure is None:
                try:
                    position, uncertainty = bbox_world_point(
                        detection["bbox"], depth, intrinsics, camera, frame.get("depth_kind", "z")
                    )
                    geometry = {
                        "position": tuple(position.tolist()),
                        "uncertainty_m": uncertainty,
                        "coordinate_frame": coordinate,
                        "units": "m",
                    }
                except (ValueError, KeyError, TypeError) as exc:
                    failure = str(exc)
            observation = Observation(
                observation_id=f"{scene}:{frame_id}:d{index}",
                scene_id=scene,
                frame_id=frame_id,
                observed_at=timestamp,
                available_at=available,
                source=(
                    f"{detection.get('source', '2d_detection')}+{source}+metric_depth"
                    if geometry
                    else f"{detection.get('source', '2d_detection')}+non_metric"
                ),
                label=detection["label"],
                confidence=detection["confidence"],
                color=detection.get("color"),
                dynamic=detection.get("dynamic", detection["label"] in {"car", "person", "truck"}),
                instance_key=detection.get("track_id"),
                evidence_path=frame.get("rgb"),
                **geometry,
            )
            entities.append(memory.observe(observation))
            if failure:
                rejected.append({"detection": index, "reason": failure, "retained_as_non_metric": True})
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append({"detection": index, "reason": str(exc), "retained_as_non_metric": False})
    return {"entity_ids": entities, "rejected": rejected, "scene_id": scene, "available_at": available}


def replay_world(frames, output, *, episode="world-replay", base_dir=None, default_scene="scene-0"):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    store = EventStore(output / "world.sqlite")
    memory = WorldMemory(store, episode)
    rows, final_time = [], 0.0
    raw_hash = hashlib.sha256()
    try:
        with (
            (output / "raw_observations.jsonl").open("w") as raw,
            (output / "update_trace.jsonl").open("w") as trace,
        ):
            for index, frame in enumerate(frames):
                serialized = {key: value for key, value in frame.items() if key != "depth_array"}
                if "depth_array" in frame:
                    array = np.asarray(frame["depth_array"])
                    serialized["depth_array_record"] = {
                        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                        "shape": list(array.shape),
                        "dtype": str(array.dtype),
                    }
                text = json.dumps(serialized, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                raw.write(text)
                raw_hash.update(text.encode())
                available = float(frame.get("available_at", frame["timestamp"]))
                if available < final_time:
                    raise ValueError("Replay input must be in nondecreasing availability order")
                final_time = available
                row = {
                    "frame_index": index,
                    "frame_id": frame["frame_id"],
                    **ingest_world_frame(memory, frame, base_dir, default_scene),
                }
                view = memory.snapshot(final_time)
                row["revision"] = view.revision
                row["state"] = view.summary().to_dict()
                compile_world(view, output / "revisions" / f"step_{index:04d}_r{view.revision}")
                trace.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
        final = memory.snapshot(final_time)
        manifest = compile_world(final, output / "artifact")
        loaded = load_world(output / "artifact")
        probes = []
        for scene in sorted({row["scene_id"] for row in rows}):
            program = f"found = mem.find(scene_id={scene!r})\nReturnEvidence(found)\n"
            result = run_world_program(program, loaded)
            assert result["evidence"]["value"] == final.find(scene).value
            probes.append({"program": program, **result})
            found = final.find(scene).value["entities"]
            for entity in found[:32]:
                uid = entity["entity_id"]
                program = f"state = mem.position({uid!r})\nReturnEvidence(state)\n"
                result = run_world_program(program, loaded)
                assert result["evidence"] == run_world_program(program, final)["evidence"]
                probes.append({"program": program, **result})
            if len(found) >= 2:
                a, b = [entity["entity_id"] for entity in found[:2]]
                program = f"distance = mem.distance({a!r}, {b!r})\nReturnEvidence(distance)\n"
                result = run_world_program(program, loaded)
                assert result["evidence"] == run_world_program(program, final)["evidence"]
                probes.append({"program": program, **result})
        (output / "query_probes.json").write_text(json.dumps(probes, indent=2, ensure_ascii=False) + "\n")
        summary = {
            "schema": "world-replay-v1",
            "episode": episode,
            "frames": len(rows),
            "raw_observations_sha256": raw_hash.hexdigest(),
            "memory": final.summary().to_dict(),
            "rejected": sum(len(row["rejected"]) for row in rows),
            "retained_non_metric": sum(
                bool(item.get("retained_as_non_metric")) for row in rows for item in row["rejected"]
            ),
            "metric_observations": sum(f.observation.position is not None for f in final.state.facts),
            "non_metric_observations": sum(f.observation.position is None for f in final.state.facts),
            "artifact": manifest,
            "code_data_roundtrip_equal": loaded.summary().to_dict() == final.summary().to_dict(),
            "query_probes": len(probes),
            "api_requests": 0,
            "model_generated_state": False,
            "benchmark_claim": False,
            "latency_s": time.monotonic() - started,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        return summary
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "replay"):
        item = sub.add_parser(name)
        item.add_argument("--out", required=True)
        item.add_argument("--episode", default="world-v1")
        item.add_argument("--scene-id", default="scene-0")
        if name == "replay":
            item.add_argument("--observations", required=True)
    query = sub.add_parser("query")
    query.add_argument("--artifact", required=True)
    query.add_argument("--program", required=True)
    args = parser.parse_args()
    if args.command == "query":
        result = run_world_program(Path(args.program).read_text(), load_world(args.artifact))
    else:
        base_dir = None
        if args.command == "demo":
            from .demo import synthetic_frames

            def frames():
                yield from synthetic_frames(Path(args.out) / "frames")

            stream = frames()
        else:
            path = Path(args.observations).resolve()
            stream = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            base_dir = path.parent
        result = replay_world(
            stream, args.out, episode=args.episode, base_dir=base_dir, default_scene=args.scene_id
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
