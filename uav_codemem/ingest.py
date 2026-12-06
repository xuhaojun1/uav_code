"""Trusted observation writer. Models supply 2D detections, never world coordinates."""

from pathlib import Path

import numpy as np

from .geometry import backproject, bbox_world_point, cell_id, point, transform


def ingest_frame(memory, frame, *, base_dir=None, target_label=None):
    timestamp = float(frame["timestamp"])
    camera = transform(frame["world_from_camera"])
    position = point(frame.get("position", camera[:3, 3]))
    k = np.asarray(frame["intrinsics"], dtype=float)
    depth = frame.get("depth_array")
    if depth is None:
        path = Path(frame["depth"])
        if not path.is_absolute() and base_dir:
            path = Path(base_dir) / path
        depth = np.load(path, allow_pickle=False)
    if not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("Ingest requires raw floating metric depth")
    available_at = frame.get("available_at", timestamp)
    memory.append(
        "ego",
        timestamp,
        {
            "position": position.tolist(),
            "world_from_camera": camera.tolist(),
            "body_rotation": frame.get("body_rotation"),
            "velocity": frame.get("velocity"),
            "frame_id": frame["frame_id"],
            "collision": frame.get("collision", False),
            "pose_source": frame.get("pose_source", "provided_sensor"),
        },
        available_at=available_at,
        event_id=f"{memory.episode}:{frame['frame_id']}:ego",
    )
    entities, rejected = [], []
    for detection in frame.get("detections", [])[:30]:
        try:
            world_point, uncertainty = bbox_world_point(
                detection["bbox"], depth, k, camera, frame.get("depth_kind", "z")
            )
            entity_id = memory.observe_entity(
                timestamp,
                label=detection["label"],
                color=detection.get("color"),
                p_world=world_point,
                uncertainty_m=uncertainty,
                confidence=float(detection["confidence"]),
                dynamic=detection.get("dynamic", detection["label"] in {"car", "person", "truck"}),
                frame_id=frame["frame_id"],
                camera_position=camera[:3, 3],
                evidence_path=frame.get("rgb"),
                source=detection.get("source", "provided_2d_detection"),
                available_at=available_at,
            )
            entities.append(entity_id)
            if np.linalg.norm(world_point[:2] - position[:2]) < 25:
                memory.append(
                    "visit",
                    timestamp,
                    {
                        "entity_id": entity_id,
                        "frame_id": frame["frame_id"],
                        "definition": "visible_and_within_25m_horizontal",
                    },
                    available_at=available_at,
                )
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append(str(exc))
    # Sparse view coverage is conservative: these hits do NOT prove that a full cell was searched.
    sampled_cells = set()
    h, w = depth.shape
    for v in np.linspace(h * 0.35, h * 0.75, 3).astype(int):
        for u in np.linspace(w * 0.15, w * 0.85, 5).astype(int):
            d = float(depth[v, u])
            if 0.1 < d < 80:
                optical = backproject(float(u), float(v), d, k, frame.get("depth_kind", "z"))
                p = camera[:3, :3] @ optical + camera[:3, 3]
                sampled_cells.add(cell_id(p, memory.cell_size))
    for cell in sampled_cells:
        memory.append(
            "coverage",
            timestamp,
            {"cell": cell, "quality": 0.35, "source": "sparse_depth_hits_not_full_visibility"},
            available_at=available_at,
        )
    # Strong coverage/negative evidence is accepted only from an explicit trusted observation record.
    for entry in frame.get("coverage", []):
        quality = float(entry["quality"])
        if not 0 <= quality <= 1:
            raise ValueError("Coverage quality must be in [0,1]")
        memory.append("coverage", timestamp, entry, available_at=available_at)
        if target_label and quality >= 0.8 and entry.get("target_absent_verified"):
            memory.append(
                "negative",
                timestamp,
                {
                    "cell": entry["cell"],
                    "label": target_label,
                    "quality": quality,
                    "ttl_s": 30.0,
                    "source": "verified_visible_region",
                },
                available_at=available_at,
            )
    return {"entity_ids": entities, "rejected_detections": rejected, "depth": depth, "intrinsics": k}
