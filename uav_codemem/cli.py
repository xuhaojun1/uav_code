import argparse
import json
import time
from collections import Counter
from pathlib import Path

import requests

from .agent import CodeAgent, template_program
from .demo import synthetic_frames
from .ingest import ingest_frame
from .memory import Memory
from .safety import ActionValidator, SafetyConfig
from .store import EventStore


def prepare_output(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "memory.sqlite").exists():
        raise ValueError("Run directory already contains memory.sqlite; select a new --out to preserve it")
    return out


def process_frames(frames, out, args, base_dir=None, env=None):
    store = EventStore(out / "memory.sqlite")
    memory = Memory(store, args.episode)
    agent = CodeAgent(args.code_endpoint)
    validator = ActionValidator(SafetyConfig(target_label=args.label, target_color=args.color))
    records = []
    start = time.monotonic()
    try:
        for index, frame in enumerate(frames):
            perception_log = None
            if args.vision_endpoint:
                from .perception import detect

                try:
                    frame["detections"], perception_log = detect(args.vision_endpoint, frame["rgb"])
                except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                    frame["detections"] = []
                    perception_log = {"error": f"{type(exc).__name__}: {exc}"}
            if env:
                frame["available_at"] = max(frame["timestamp"], env.now())
            with (out / "processed_observations.jsonl").open("a") as stream:
                stream.write(
                    json.dumps({key: value for key, value in frame.items() if key != "depth_array"}) + "\n"
                )
            ingestion = ingest_frame(memory, frame, base_dir=base_dir, target_label=args.label)
            available_at = frame.get("available_at", frame["timestamp"])
            view = memory.snapshot(available_at)
            rejected_detections = ingestion["rejected_detections"]
            result = agent.decide(
                view, args.task, template_program(args.label, args.color, args.east_of_bridge)
            )
            safety_frame = None
            if env and args.allow_motion:
                # Never translate using a depth buffer captured before slow model inference.
                safety_frame = env.capture(out / "validation_frames", index, frame_prefix="validation")
                safety_frame["available_at"] = max(safety_frame["timestamp"], env.now())
                ingestion = ingest_frame(memory, safety_frame)
            if env:
                available_at = max(available_at, env.now())
                view = memory.snapshot(available_at)
            action = validator.validate(
                result["decision"],
                view,
                depth=ingestion["depth"],
                intrinsics=ingestion["intrinsics"],
                depth_kind=frame.get("depth_kind", "z"),
            )
            if perception_log and perception_log.get("error"):
                action = {"kind": "hold", "accepted": False, "reason": "perception failed; no motion"}
            memory.append(
                "decision",
                frame["timestamp"],
                {
                    "decision": result["decision"],
                    "action": action,
                    "source": result["source"],
                    "frame_id": frame["frame_id"],
                },
                available_at=available_at,
            )
            record = {
                "step": index,
                "timestamp": frame["timestamp"],
                "available_at": available_at,
                "collision": bool(frame.get("collision") or (safety_frame and safety_frame.get("collision"))),
                "validation_frame_id": safety_frame["frame_id"] if safety_frame else None,
                "memory_version": store.version,
                "entity_count": view.summary()["entity_count"],
                "perception": perception_log,
                "ingest_rejections": rejected_detections,
                **result,
                "validated_action": action,
            }
            records.append(record)
            (out / f"step_{index:04d}.py").write_text(result["code"])
            print(
                json.dumps(
                    {
                        "step": index,
                        "entities": record["entity_count"],
                        "source": result["source"],
                        "decision": result["decision"],
                        "action": action,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if env and args.allow_motion:
                outcome = env.execute(action)
                executed_at = max(available_at, env.now())
                record["action_outcome"] = outcome
                record["collision"] = record["collision"] or bool(outcome and outcome.get("collision"))
                memory.append(
                    "action",
                    executed_at,
                    {"executed": action, "frame_id": frame["frame_id"], "outcome": outcome},
                    available_at=executed_at,
                )
                record["executed_at"] = executed_at
            with (out / "trace.jsonl").open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            if env and (record["collision"] or result["decision"]["kind"] == "stop"):
                break
        final_time = max(
            (record.get("executed_at", record["available_at"]) for record in records), default=0.0
        )
        summary = {
            "mode": args.command,
            "episode": args.episode,
            "steps": len(records),
            "event_count": store.version,
            "decision_counts": dict(Counter(r["decision"]["kind"] for r in records)),
            "code_sources": dict(Counter(r["source"] for r in records)),
            "perception_failures": sum(
                bool(r["perception"] and r["perception"].get("error")) for r in records
            ),
            "collision_frames": sum(r["collision"] for r in records),
            "accepted_action_counts": dict(
                Counter(
                    r["validated_action"]["kind"] for r in records if r["validated_action"].get("accepted")
                )
            ),
            "latency_s": time.monotonic() - start,
            "memory": memory.snapshot(final_time).summary(),
            "benchmark_claim": False,
            "motion_enabled": bool(env and args.allow_motion),
            "verified_found": any(
                r["validated_action"].get("accepted")
                and r["validated_action"].get("kind") == "report"
                and r["validated_action"].get("status") == "found"
                for r in records
            ),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description="UAV-CodeMem simulation/replay prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ["demo", "replay", "airsim"]:
        p = subparsers.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--episode", default=name)
        p.add_argument("--task", default="Find the red car and recheck stale sightings")
        p.add_argument("--label", default="car")
        p.add_argument("--color", default="red")
        p.add_argument("--east-of-bridge", action="store_true")
        p.add_argument("--code-endpoint")
        p.add_argument("--vision-endpoint")
        if name == "demo":
            p.add_argument("--seed", type=int, default=0)
        elif name == "replay":
            p.add_argument("--observations", required=True)
        else:
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=41451)
            p.add_argument("--vehicle", default="Drone1")
            p.add_argument("--camera", default="0")
            p.add_argument("--steps", type=int, default=4)
            p.add_argument("--allow-motion", action="store_true")
            p.add_argument("--altitude", type=float, default=10.0)
            p.add_argument("--takeoff-mode", choices=["velocity", "altitude", "builtin"], default="velocity")
    args = parser.parse_args()
    out = prepare_output(args.out)
    if args.command == "demo":
        frames = synthetic_frames(out / "frames", args.seed)
        summary = process_frames(frames, out, args)
    elif args.command == "replay":
        path = Path(args.observations).resolve()
        frames = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        summary = process_frames(frames, out, args, base_dir=path.parent)
    else:
        from .airsim_env import AirSimEnv

        env = AirSimEnv(args.host, args.port, args.vehicle, args.camera, args.allow_motion)
        initialization = None
        try:
            if args.allow_motion:
                initialization = env.takeoff(args.altitude, args.takeoff_mode)

            def capture_stream():
                for index in range(args.steps):
                    frame = env.capture(out / "frames", index)
                    with (out / "observations.jsonl").open("a") as stream:
                        stream.write(json.dumps(frame) + "\n")
                    yield frame

            summary = process_frames(capture_stream(), out, args, env=env)
        finally:
            cleanup = env.close()
        summary["cleanup"] = cleanup
        summary["initialization"] = initialization
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"out": str(out), "steps": summary["steps"], "code_sources": summary["code_sources"]}))


if __name__ == "__main__":
    main()
