"""Meters, ENU world coordinates, and optical camera axes (right/down/forward)."""

from __future__ import annotations

import math

import numpy as np

ENU_FROM_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FRD_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def point(value) -> np.ndarray:
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected a finite xyz point in meters")
    return p


def transform(value) -> np.ndarray:
    t = np.asarray(value, dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError("Expected a finite 4x4 rigid transform")
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous transform")
    r = t[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(r), 1.0, atol=1e-4):
        raise ValueError("Transform rotation must be orthonormal and right handed")
    return t


def quaternion_rotation(q) -> np.ndarray:
    """Quaternion input order: x,y,z,w (AirSim RPC order is named fields)."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("Invalid quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def camera_transform_from_airsim(position_ned, quaternion_xyzw) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = ENU_FROM_NED @ quaternion_rotation(quaternion_xyzw) @ FRD_FROM_OPTICAL
    t[:3, 3] = ENU_FROM_NED @ point(position_ned)
    return transform(t)


def camera_intrinsics(width: int, height: int, horizontal_fov_deg: float) -> np.ndarray:
    if width <= 0 or height <= 0 or not 0 < horizontal_fov_deg < 180:
        raise ValueError("Invalid camera dimensions/FOV")
    focal = width / (2 * math.tan(math.radians(horizontal_fov_deg) / 2))
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.0]])


def backproject(u: float, v: float, depth_m: float, intrinsics, depth_kind="z") -> np.ndarray:
    k = np.asarray(intrinsics, dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid intrinsics")
    if not np.isfinite(depth_m) or depth_m <= 0:
        raise ValueError("Invalid metric depth")
    ray = np.linalg.solve(k, np.array([u, v, 1.0]))
    if depth_kind == "z":
        return ray * depth_m / ray[2]
    if depth_kind == "ray":
        return ray * depth_m / np.linalg.norm(ray)
    raise ValueError("depth_kind must be z or ray; normalized/uint8 depth needs explicit decoding")


def bbox_world_point(bbox, depth, intrinsics, world_from_camera, depth_kind="z"):
    d = np.asarray(depth)
    if d.ndim != 2 or not np.issubdtype(d.dtype, np.floating):
        raise ValueError("Depth must be a floating HxW array in meters, not encoded uint8")
    x1, y1, x2, y2 = map(float, bbox)
    h, w = d.shape
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError("Bounding box outside depth image")
    # Inner half of the box reduces background leakage; median is not a 3D object extent.
    xa, xb = int(x1 + 0.25 * (x2 - x1)), max(int(x1 + 0.75 * (x2 - x1)), int(x1) + 1)
    ya, yb = int(y1 + 0.25 * (y2 - y1)), max(int(y1 + 0.75 * (y2 - y1)), int(y1) + 1)
    values = d[ya:yb, xa:xb]
    values = values[np.isfinite(values) & (values > 0.1) & (values < 2000)]
    if not values.size:
        raise ValueError("No valid depth inside detection")
    z = float(np.median(values))
    mad = float(np.median(np.abs(values - z)))
    optical = backproject((x1 + x2) / 2, (y1 + y2) / 2, z, intrinsics, depth_kind)
    t = transform(world_from_camera)
    return t[:3, :3] @ optical + t[:3, 3], max(0.3, mad + z * 0.015)


def egocentric(p_world, world_from_camera) -> dict:
    t = transform(world_from_camera)
    p = t[:3, :3].T @ (point(p_world) - t[:3, 3])
    return {
        "xyz_camera_m": p.tolist(),
        "distance_m": float(np.linalg.norm(p)),
        "bearing_deg": math.degrees(math.atan2(p[0], p[2])),
        "reference_frame": "camera_optical",
    }


def cell_id(p, cell_size: float = 10.0) -> str:
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    x, y, _ = point(p)
    return f"{math.floor(x / cell_size)}:{math.floor(y / cell_size)}"
