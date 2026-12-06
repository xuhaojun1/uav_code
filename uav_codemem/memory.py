"""Causal materialized memory: entities, ego/events, coverage and verified evidence."""

from __future__ import annotations

import copy
import math

import numpy as np

from .geometry import cell_id, egocentric, point, transform
from .store import EventStore


class Memory:
    def __init__(self, store: EventStore, episode: str, cell_size=10.0):
        self.store, self.episode, self.cell_size = store, episode, float(cell_size)

    def append(self, kind, timestamp, payload, **kwargs):
        return self.store.append(self.episode, kind, timestamp, payload, **kwargs)

    def snapshot(self, as_of, version=None) -> MemoryView:
        events = self.store.events(self.episode, float(as_of), version)
        return MemoryView(events, float(as_of), self.cell_size)

    def observe_entity(
        self,
        timestamp,
        *,
        label,
        p_world,
        confidence,
        frame_id,
        camera_position,
        color=None,
        uncertainty_m=1.0,
        dynamic=False,
        evidence_path=None,
        track_id=None,
        available_at=None,
        source="detector",
        footprint=None,
    ):
        p = point(p_world)
        camera = point(camera_position)
        if (
            not label
            or not frame_id
            or not 0 <= confidence <= 1
            or not math.isfinite(uncertainty_m)
            or uncertainty_m <= 0
        ):
            raise ValueError("Invalid entity observation")
        label = label.strip().lower()
        # Association can use already-arrived older captures, never a newer capture.
        processing_time = timestamp if available_at is None else available_at
        eligible = [
            event
            for event in self.store.events(self.episode, processing_time)
            if event["observed_at"] <= timestamp
        ]
        view = MemoryView(eligible, timestamp, self.cell_size)
        candidates = view.find(label=label, color=color)
        match = None
        for entity in candidates:
            distance = float(np.linalg.norm(p - point(entity["p_world"])))
            gate = (5.0 if dynamic else 12.0) + min(uncertainty_m + entity["uncertainty_m"], 6.0)
            track_match = track_id and entity.get("track_id") == track_id
            compatible = (distance <= gate and (not dynamic or timestamp - entity["last_seen"] < 30)) or (
                track_match and distance <= gate
            )
            if compatible and (match is None or distance < match[0]):
                match = (distance, entity["id"])
        entity_id = match[1] if match else f"e_{self.store.version + 1:06d}"
        self.append(
            "entity",
            timestamp,
            {
                "id": entity_id,
                "label": label,
                "color": color.lower() if color else None,
                "p_world": p.tolist(),
                "confidence": float(confidence),
                "frame_id": str(frame_id),
                "camera_position": camera.tolist(),
                "uncertainty_m": float(uncertainty_m),
                "dynamic": bool(dynamic),
                "evidence_path": evidence_path,
                "track_id": track_id,
                "source": source,
                "footprint": footprint,
            },
            available_at=available_at,
        )
        return entity_id


class MemoryView:
    """Only these read methods are exposed to the restricted code interpreter."""

    CODE_METHODS = frozenset(
        {
            "find",
            "entity",
            "last_visit",
            "east_region",
            "within",
            "frontier",
            "confirmed",
            "stale",
            "ego",
            "summary",
            "history",
            "relation",
        }
    )

    def __init__(self, events, as_of, cell_size):
        self.as_of, self.cell_size = as_of, cell_size
        self._entities, self._coverage, self._negative = {}, {}, []
        self._visits, self._ego, self._history = [], None, []
        for event in events:
            kind, p, t = event["kind"], event["payload"], event["observed_at"]
            if kind == "entity":
                entity = self._entities.get(p["id"])
                if entity is None:
                    entity = {"id": p["id"], "first_seen": t, "observations": [], "p_world": p["p_world"]}
                    self._entities[p["id"]] = entity
                entity["observations"].append({**p, "timestamp": t})
                for key in (
                    "label",
                    "color",
                    "confidence",
                    "uncertainty_m",
                    "dynamic",
                    "track_id",
                    "footprint",
                ):
                    entity[key] = p.get(key)
                entity["last_seen"] = t
                # Recompute solely from eligible events, including all attributes and keyframes.
                if p["dynamic"]:
                    entity["p_world"] = p["p_world"]
                else:
                    obs = entity["observations"]
                    weights = np.array([o["confidence"] / max(o["uncertainty_m"] ** 2, 0.01) for o in obs])
                    entity["p_world"] = np.average(
                        [o["p_world"] for o in obs], axis=0, weights=weights if weights.sum() else None
                    ).tolist()
            elif kind == "ego":
                transform(p["world_from_camera"])
                self._ego = {**p, "timestamp": t}
                self._history.append({"kind": kind, **p, "timestamp": t})
            elif kind == "visit":
                self._visits.append({**p, "timestamp": t})
                self._history.append({"kind": kind, **p, "timestamp": t})
            elif kind == "coverage":
                old = self._coverage.get(p["cell"], {"quality": 0.0, "visits": 0})
                self._coverage[p["cell"]] = {
                    "quality": max(old["quality"], p["quality"]),
                    "visits": old["visits"] + 1,
                    "last_seen": t,
                }
            elif kind == "negative":
                self._negative.append({**p, "timestamp": t})
            elif kind in {"action", "decision", "task"}:
                self._history.append({"kind": kind, **p, "timestamp": t})

    def find(self, label=None, color=None, min_confidence=0.0) -> list[dict]:
        result = [
            e
            for e in self._entities.values()
            if (label is None or label.lower() in e["label"])
            and (color is None or e["color"] == color.lower())
            and e["confidence"] >= min_confidence
        ]
        return [
            self._public(e)
            for e in sorted(result, key=lambda e: (-e["confidence"], -e["last_seen"], e["id"]))
        ]

    @staticmethod
    def _public(entity):
        data = {key: value for key, value in entity.items() if key != "observations"}
        data["observation_count"] = len(entity["observations"])
        data["evidence_frames"] = [o["frame_id"] for o in entity["observations"][-4:]]
        return copy.deepcopy(data)

    def entity(self, entity_id):
        entity = self._entities.get(entity_id)
        return self._public(entity) if entity else None

    def last_visit(self, label=None):
        for visit in reversed(self._visits):
            entity = self._entities.get(visit["entity_id"])
            if entity and (label is None or label.lower() in entity["label"]):
                return self._public(entity)
        return None

    def east_region(self, entity, radius_m=60.0):
        if not 0 < radius_m <= 1000:
            raise ValueError("Invalid region radius")
        x, y, _ = point(entity["p_world"])
        return {"xmin": x, "xmax": x + radius_m, "ymin": y - radius_m, "ymax": y + radius_m}

    def within(self, entities, region):
        return [
            copy.deepcopy(e)
            for e in entities
            if region["xmin"] <= e["p_world"][0] <= region["xmax"]
            and region["ymin"] <= e["p_world"][1] <= region["ymax"]
        ]

    def confirmed(self, entity_id, min_confidence=0.65, baseline_m=1.0):
        """Independent positive observations, not an LLM's verbal confidence alone."""
        entity = self._entities.get(entity_id)
        if not entity:
            return False
        seen = {}
        for obs in entity["observations"]:
            if obs["confidence"] >= min_confidence:
                seen[obs["frame_id"]] = obs["camera_position"]
        positions = list(seen.values())
        return any(
            np.linalg.norm(point(a) - point(b)) >= baseline_m
            for i, a in enumerate(positions)
            for b in positions[i + 1 :]
        )

    def stale(self, entity_id, ttl_s=None):
        entity = self._entities.get(entity_id)
        if not entity:
            return True
        ttl_s = (5.0 if entity["dynamic"] else 120.0) if ttl_s is None else ttl_s
        return self.as_of - entity["last_seen"] > ttl_s

    def relation(self, entity_id, frame="camera"):
        entity = self._entities.get(entity_id)
        if not entity or not self._ego:
            return None
        if frame != "camera":
            raise ValueError("Only camera-relative relation is supported; body axes must not be conflated")
        return egocentric(entity["p_world"], self._ego["world_from_camera"])

    def frontier(self, region=None, label=None, max_distance_m=30.0, altitude_m=None):
        if not self._ego:
            return None
        if not 0 < max_distance_m <= 100:
            raise ValueError("Invalid frontier radius")
        pose = self._ego["position"]
        altitude = pose[2] if altitude_m is None else altitude_m
        candidates = []
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                p = [pose[0] + dx * self.cell_size, pose[1] + dy * self.cell_size, altitude]
                distance = float(np.linalg.norm(point(p) - point(pose)))
                if distance < 1 or distance > max_distance_m:
                    continue
                if region and not (
                    region["xmin"] <= p[0] <= region["xmax"] and region["ymin"] <= p[1] <= region["ymax"]
                ):
                    continue
                cell = cell_id(p, self.cell_size)
                c = self._coverage.get(cell, {"quality": 0.0, "visits": 0})
                # Negatives are discounted, expire, and never make a region logically impossible.
                negative = sum(
                    n["quality"]
                    for n in self._negative
                    if n["cell"] == cell
                    and (label is None or n["label"] == label)
                    and self.as_of - n["timestamp"] < n.get("ttl_s", 30.0)
                )
                score = 1.0 - c["quality"] - 0.08 * c["visits"] - 0.3 * min(negative, 1.0) - 0.005 * distance
                candidates.append((score, p, cell))
        if not candidates:
            return None
        score, p, cell = max(candidates, key=lambda row: (row[0], -abs(row[1][0]), -abs(row[1][1])))
        return {"waypoint": p, "cell": cell, "score": float(score), "kind": "heuristic_coverage_frontier"}

    def ego(self):
        return copy.deepcopy(self._ego)

    def history(self, kind=None, limit=20):
        if not 0 <= limit <= 100:
            raise ValueError("History limit must be between 0 and 100")
        entries = [entry for entry in self._history if kind is None or entry["kind"] == kind]
        return copy.deepcopy(entries[-limit:] if limit else [])

    def summary(self):
        return {
            "as_of": self.as_of,
            "entity_count": len(self._entities),
            "entities": self.find()[:30],
            "ego": self.ego(),
            "visited_cells": len(self._coverage),
            "history": self.history(limit=12),
        }
