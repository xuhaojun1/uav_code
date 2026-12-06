"""Deterministic synthetic sensor replay; this is not a navigation benchmark."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import camera_intrinsics


def synthetic_frames(out_dir, seed=0):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = 320, 240
    k = camera_intrinsics(width, height, 90.0)
    shift = float(rng.uniform(-1.0, 1.0))
    objects = [
        {"label": "bridge", "color": "gray", "p": np.array([shift, 22.0, 7.0]), "size": [7.0, 3.0]},
        {"label": "car", "color": "red", "p": np.array([14.0 + shift, 30.0, 2.0]), "size": [3.0, 2.0]},
    ]
    frames = []
    for index, position in enumerate(
        [[0.0, 0.0, 10.0], [2.0, 0.0, 10.0], [4.0, 0.0, 10.0], [4.0, 0.0, 10.0]]
    ):
        camera = np.eye(4)
        camera[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        camera[:3, 3] = position
        depth = np.full((height, width), 100.0, dtype=np.float32)
        image = Image.new("RGB", (width, height), "skyblue")
        draw = ImageDraw.Draw(image)
        detections = []
        for item in objects:
            if index == 3:  # Entire target leaves the current view; history remains.
                continue
            optical = camera[:3, :3].T @ (item["p"] - position)
            projected = k @ optical
            u, v = projected[:2] / projected[2]
            sx, sy = np.array(item["size"]) * k[0, 0] / optical[2]
            bbox = [
                max(0.0, u - sx / 2),
                max(0.0, v - sy / 2),
                min(width, u + sx / 2),
                min(height, v + sy / 2),
            ]
            x1, y1, x2, y2 = map(int, bbox)
            depth[y1:y2, x1:x2] = optical[2]
            draw.rectangle([x1, y1, x2, y2], fill=item["color"])
            detections.append(
                {
                    "label": item["label"],
                    "color": item["color"],
                    "bbox": bbox,
                    "confidence": 0.9,
                    "source": "synthetic_projected_annotation",
                }
            )
        timestamp = [0.0, 1.0, 2.0, 12.0][index]
        frame_id = f"frame_{index:05d}"
        image_path, depth_path = out_dir / f"{frame_id}.png", out_dir / f"{frame_id}.depth.npy"
        image.save(image_path)
        np.save(depth_path, depth)
        frames.append(
            {
                "frame_id": frame_id,
                "timestamp": timestamp,
                "rgb": str(image_path.resolve()),
                "depth": str(depth_path.resolve()),
                "depth_kind": "z",
                "intrinsics": k.tolist(),
                "world_from_camera": camera.tolist(),
                "position": position,
                "pose_source": "synthetic_known_camera",
                "detections": detections,
            }
        )
    (out_dir / "observations.jsonl").write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")
    return frames
