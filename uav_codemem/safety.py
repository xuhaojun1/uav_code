"""Conservative simulation-only waypoint checking; not a collision-free planner."""

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import point, transform


@dataclass
class SafetyConfig:
    bounds_min: list = field(default_factory=lambda: [-80.0, -80.0, 2.0])
    bounds_max: list = field(default_factory=lambda: [80.0, 80.0, 30.0])
    max_step_m: float = 4.0
    speed_m_s: float = 2.0
    obstacle_margin_m: float = 2.0
    require_depth: bool = True
    max_sensor_age_s: float = 5.0
    target_label: str | None = None
    target_color: str | None = None


class ActionValidator:
    def __init__(self, config=None):
        self.config = config or SafetyConfig()

    def matches_task(self, entity):
        return (
            bool(entity)
            and (self.config.target_label is None or self.config.target_label.lower() in entity["label"])
            and (self.config.target_color is None or self.config.target_color.lower() == entity["color"])
        )

    def validate(self, decision, view, *, depth=None, intrinsics=None, depth_kind="z"):
        kind = decision.get("kind")
        if kind not in {"search", "inspect", "approach", "hold", "stop", "report"}:
            return {"kind": "hold", "reason": "invalid decision kind", "accepted": False}
        if kind in {"hold", "stop", "report"}:
            if kind == "report" and decision.get("status") == "found":
                entity_id = decision.get("entity_id")
                if (
                    not self.matches_task(view.entity(entity_id))
                    or not view.confirmed(entity_id)
                    or view.stale(entity_id)
                ):
                    return {
                        "kind": "hold",
                        "reason": "found report lacks fresh independent evidence",
                        "accepted": False,
                    }
            return {**decision, "accepted": True}
        ego = view.ego()
        if not ego:
            return {"kind": "hold", "reason": "missing ego state", "accepted": False}
        if ego.get("collision", False):
            return {"kind": "hold", "reason": "collision reported", "accepted": False}
        if view.as_of - ego["timestamp"] > self.config.max_sensor_age_s:
            return {"kind": "hold", "reason": "ego/depth capture is stale", "accepted": False}
        position = point(ego["position"])
        if kind in {"inspect", "approach"}:
            target = view.entity(decision.get("entity_id"))
            if not target:
                return {"kind": "hold", "reason": "entity does not exist", "accepted": False}
            if not self.matches_task(target):
                return {
                    "kind": "hold",
                    "reason": "entity does not match explicit task target",
                    "accepted": False,
                }
            if kind == "approach" and (not view.confirmed(target["id"]) or view.stale(target["id"])):
                return {"kind": "hold", "reason": "unconfirmed/stale target", "accepted": False}
            # Remain at flight altitude: a target centroid is NOT a landing coordinate.
            destination = np.array([*target["p_world"][:2], position[2]])
            if kind == "inspect":
                delta = destination - position
                if np.linalg.norm(delta[:2]) > 1e-6:
                    destination = position + delta / max(np.linalg.norm(delta), 1e-6) * min(
                        2.0, np.linalg.norm(delta)
                    )
        else:
            try:
                destination = point(decision.get("waypoint"))
            except (ValueError, TypeError):
                return {"kind": "hold", "reason": "invalid waypoint", "accepted": False}
        if np.any(destination < self.config.bounds_min) or np.any(destination > self.config.bounds_max):
            return {"kind": "hold", "reason": "waypoint outside configured geofence", "accepted": False}
        delta = destination - position
        distance = float(np.linalg.norm(delta))
        destination = position + delta / max(distance, 1e-6) * min(distance, self.config.max_step_m)
        if distance < 0.5:
            return {"kind": "hold", "reason": "already at supported position", "accepted": True}
        if self.config.require_depth:
            if depth is None or intrinsics is None:
                return {"kind": "hold", "reason": "metric depth required for motion", "accepted": False}
            t = transform(ego["world_from_camera"])
            camera_point = t[:3, :3].T @ (destination - t[:3, 3])
            k = np.asarray(intrinsics)
            projection = k @ camera_point
            h, w = depth.shape
            if camera_point[2] <= 0.1 or not (
                0 <= projection[0] / projection[2] < w and 0 <= projection[1] / projection[2] < h
            ):
                # Rotation first, then reacquire depth before considering translation.
                yaw_ned = math.degrees(math.atan2(delta[0], delta[1]))
                return {
                    "kind": "rotate",
                    "yaw_ned_deg": yaw_ned,
                    "accepted": True,
                    "reason": "reobserve proposed direction before translation",
                }
            u, v = int(projection[0] / projection[2]), int(projection[1] / projection[2])
            window = np.asarray(depth[max(0, v - 12) : min(h, v + 13), max(0, u - 12) : min(w, u + 13)])
            values = window[np.isfinite(window) & (window > 0.1)]
            required = camera_point[2] if depth_kind == "z" else np.linalg.norm(camera_point)
            if not values.size or np.percentile(values, 10) < required + self.config.obstacle_margin_m:
                return {"kind": "hold", "reason": "depth corridor blocked/unknown", "accepted": False}
        return {
            "kind": "move",
            "waypoint": destination.tolist(),
            "speed_m_s": self.config.speed_m_s,
            "accepted": True,
            "reason": "bounded simulator waypoint",
            "intent": kind,
        }
