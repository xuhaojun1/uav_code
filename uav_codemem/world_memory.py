"""V1 evidence-first world memory. No model-generated writes or flight control.

Observations and resolutions are immutable events. Typed, read-only views are
reconstructed at a knowledge time and revision. Conflicting static positions
remain ambiguous until an explicit evidence-backed resolution is accepted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass

from .store import EventStore

SCHEMA = "uav-world-memory-v1"


def _text(value, name, maximum=512):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{name} must be a nonempty string of at most {maximum} characters")
    return value.strip()


def _number(value, name, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid {name}")
    return float(value)


def _stable_id(*values):
    raw = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


@dataclass(frozen=True)
class WorldConfig:
    static_ttl_s: float = 60.0
    dynamic_ttl_s: float = 5.0
    min_confidence: float = 0.2
    innovation_sigma: float = 3.0
    association_margin_m: float = 2.0
    max_dynamic_speed_mps: float = 80.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            _number(value, name)
        if not 0 <= self.min_confidence <= 1 or self.innovation_sigma <= 0:
            raise ValueError("Invalid confidence/sigma configuration")


@dataclass(frozen=True)
class Observation:
    observation_id: str
    scene_id: str
    frame_id: str
    observed_at: float
    available_at: float
    source: str
    label: str
    confidence: float
    position: tuple[float, float, float] | None = None
    uncertainty_m: float | None = None
    coordinate_frame: str | None = None
    units: str | None = None
    instance_key: str | None = None
    color: str | None = None
    dynamic: bool = False
    evidence_path: str | None = None

    def __post_init__(self):
        for name in ("observation_id", "scene_id", "frame_id", "source", "label"):
            _text(getattr(self, name), name)
        _number(self.observed_at, "observed_at")
        _number(self.available_at, "available_at", self.observed_at)
        if not 0 <= _number(self.confidence, "confidence") <= 1 or type(self.dynamic) is not bool:
            raise ValueError("Invalid confidence/dynamic")
        if self.position is None:
            if any(value is not None for value in (self.uncertainty_m, self.coordinate_frame, self.units)):
                raise ValueError("Non-metric observations cannot claim geometry metadata")
        else:
            if len(self.position) != 3 or any(
                type(value) not in (int, float) or not math.isfinite(value) for value in self.position
            ):
                raise ValueError("position must contain three finite coordinates")
            if self.units != "m" or self.uncertainty_m is None or self.uncertainty_m <= 0:
                raise ValueError("Metric position needs meters and positive uncertainty")
            _number(self.uncertainty_m, "uncertainty_m")
            _text(self.coordinate_frame, "coordinate_frame")
            object.__setattr__(self, "position", tuple(float(value) for value in self.position))
        for name in ("instance_key", "color", "evidence_path"):
            if getattr(self, name) is not None:
                _text(getattr(self, name), name, 4096 if name == "evidence_path" else 512)
        object.__setattr__(self, "label", self.label.strip().lower())
        if self.color is not None:
            object.__setattr__(self, "color", self.color.strip().lower())


@dataclass(frozen=True)
class EntityFact:
    entity_id: str
    observation: Observation
    revision: int
    association: str

    def __post_init__(self):
        _text(self.entity_id, "entity_id")
        _text(self.association, "association")
        if (
            not isinstance(self.observation, Observation)
            or type(self.revision) is not int
            or self.revision < 1
        ):
            raise ValueError("Invalid entity fact/revision")


@dataclass(frozen=True)
class Resolution:
    resolution_id: str
    entity_id: str
    scene_id: str
    timestamp: float
    superseded_ids: tuple[str, ...]
    replacement_ids: tuple[str, ...]
    reason: str
    revision: int

    def __post_init__(self):
        for name in ("resolution_id", "entity_id", "scene_id", "reason"):
            _text(getattr(self, name), name)
        _number(self.timestamp, "resolution timestamp")
        object.__setattr__(self, "superseded_ids", tuple(self.superseded_ids))
        object.__setattr__(self, "replacement_ids", tuple(self.replacement_ids))
        if not self.superseded_ids or not self.replacement_ids:
            raise ValueError("A resolution needs old and replacement evidence")
        for values in (self.superseded_ids, self.replacement_ids):
            if len(values) > 128 or len(set(values)) != len(values):
                raise ValueError("Resolution evidence IDs must be distinct and bounded")
            for value in values:
                _text(value, "evidence ID")
        if set(self.superseded_ids) & set(self.replacement_ids):
            raise ValueError("Old and replacement evidence must be disjoint")


@dataclass(frozen=True)
class SceneNote:
    note_id: str
    scene_id: str
    frame_id: str
    observed_at: float
    available_at: float
    source: str
    text: str
    revision: int

    def __post_init__(self):
        for name in ("note_id", "scene_id", "frame_id", "source"):
            _text(getattr(self, name), name)
        _text(self.text, "note text", 16384)
        _number(self.observed_at, "note observed_at")
        _number(self.available_at, "note available_at", self.observed_at)


@dataclass(frozen=True)
class WorldState:
    facts: tuple[EntityFact, ...] = ()
    resolutions: tuple[Resolution, ...] = ()
    notes: tuple[SceneNote, ...] = ()

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(
            tuple(
                EntityFact(**{**fact, "observation": Observation(**fact["observation"])})
                for fact in data["facts"]
            ),
            tuple(Resolution(**value) for value in data["resolutions"]),
            tuple(SceneNote(**value) for value in data["notes"]),
        )


@dataclass(frozen=True)
class Evidence:
    value: object
    status: str
    evidence_ids: tuple[str, ...]
    revision: int
    as_of: float
    reasons: tuple[str, ...] = ()
    context_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = (
        "Positions are sensor-derived point estimates, not object extents or mesh contact.",
        "Association/uncertainty are heuristics, not calibrated identity or confidence guarantees.",
    )

    def to_dict(self):
        return copy.deepcopy(asdict(self))


class WorldView:
    METHODS = frozenset({"find", "position", "distance", "relative", "history", "notes", "summary"})

    def __init__(self, state: WorldState, config: WorldConfig, as_of: float, revision: int):
        self.as_of = _number(as_of, "as_of")
        if type(revision) is not int or revision < 0:
            raise ValueError("Invalid revision")
        self.config, self.revision = config, revision
        self.state = WorldState(
            tuple(
                f
                for f in state.facts
                if f.revision <= revision
                and f.observation.available_at <= as_of
                and f.observation.observed_at <= as_of
            ),
            tuple(p for p in state.resolutions if p.revision <= revision and p.timestamp <= as_of),
            tuple(
                n
                for n in state.notes
                if n.revision <= revision and n.available_at <= as_of and n.observed_at <= as_of
            ),
        )
        ids = [fact.observation.observation_id for fact in self.state.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate observation IDs in world state")
        self._tracks = {}
        for fact in self.state.facts:
            self._tracks.setdefault(fact.entity_id, []).append(fact)
        for facts in self._tracks.values():
            facts.sort(key=lambda f: (f.observation.observed_at, f.observation.observation_id))
            if len({f.observation.scene_id for f in facts}) != 1:
                raise ValueError("Entity identity cannot cross scenes")
        self._inactive = set()
        known = {f.observation.observation_id: f for f in self.state.facts}
        for patch in sorted(self.state.resolutions, key=lambda p: p.revision):
            evidence = (*patch.superseded_ids, *patch.replacement_ids)
            if any(
                uid not in known
                or known[uid].entity_id != patch.entity_id
                or known[uid].observation.scene_id != patch.scene_id
                for uid in evidence
            ):
                raise ValueError("Resolution references unknown or cross-entity evidence")
            if set(evidence) & self._inactive:
                raise ValueError("Resolution references already superseded evidence")
            if any(
                known[uid].revision >= patch.revision or known[uid].observation.available_at > patch.timestamp
                for uid in evidence
            ):
                raise ValueError("Resolution cannot reference future evidence/revisions")
            self._inactive.update(patch.superseded_ids)

    def at(self, timestamp):
        timestamp = _number(timestamp, "query time")
        if timestamp > self.as_of:
            raise ValueError("Queries cannot read future knowledge")
        return WorldView(self.state, self.config, timestamp, self.revision)

    def _evidence(self, value, status="ok", ids=(), reasons=(), context=()):
        return Evidence(
            value,
            status,
            tuple(dict.fromkeys(ids)),
            self.revision,
            self.as_of,
            tuple(reasons),
            tuple(dict.fromkeys(context)),
        )

    def _active(self, entity_id):
        return [
            f.observation
            for f in self._tracks.get(entity_id, [])
            if f.observation.observation_id not in self._inactive
        ]

    def position(self, entity_id, at=None):
        if at is not None:
            return self.at(at).position(entity_id)
        observations = self._active(entity_id)
        if not observations:
            return self._evidence(None, "unknown", reasons=("No available active observation",))
        if len(observations) > 256:
            return self._evidence(
                None, "capacity", reasons=("V1 position queries cap active evidence at 256",)
            )
        ids = [o.observation_id for o in observations]
        patches = [p for p in self.state.resolutions if p.entity_id == entity_id]
        context = [uid for p in patches for uid in (*p.superseded_ids, *p.replacement_ids)]
        kinds = {(o.label, o.color, o.dynamic) for o in observations}
        if len(kinds) != 1:
            return self._evidence(
                None, "ambiguous", ids, ("Conflicting semantic/motion attributes",), context
            )
        observed = [
            o for o in observations if o.confidence > 0 and o.confidence >= self.config.min_confidence
        ]
        if not observed:
            return self._evidence(None, "low_confidence", ids, context=context)
        dynamic = observed[-1].dynamic
        geometry = [o for o in observed if o.position is not None]
        if not geometry:
            return self._evidence(None, "non_metric", ids, ("No metric geometry was observed",), context)
        if dynamic:
            latest = max(o.observed_at for o in geometry)
            selected = [o for o in geometry if o.observed_at == latest]
        else:
            selected = geometry
        frames = {o.coordinate_frame for o in selected}
        if len(frames) != 1:
            return self._evidence(None, "incompatible_frame", ids, context=context)
        for index, left in enumerate(selected):
            for right in selected[index + 1 :]:
                gate = self.config.innovation_sigma * (left.uncertainty_m + right.uncertainty_m)
                if math.dist(left.position, right.position) > gate:
                    return self._evidence(
                        None, "ambiguous", ids, ("Position innovations exceed uncertainty gate",), context
                    )
        if dynamic and len(geometry) >= 2:
            previous = [
                o
                for o in geometry
                if o.observed_at < selected[-1].observed_at
                and o.coordinate_frame == selected[-1].coordinate_frame
            ]
            if previous:
                old = max(previous, key=lambda o: o.observed_at)
                new = selected[-1]
                travelled = max(
                    0, math.dist(old.position, new.position) - old.uncertainty_m - new.uncertainty_m
                )
                if travelled / (new.observed_at - old.observed_at) > self.config.max_dynamic_speed_mps:
                    return self._evidence(
                        None, "ambiguous", ids, ("Dynamic speed exceeds configured bound",), context
                    )
        weights = [o.confidence / o.uncertainty_m**2 for o in selected]
        position = [
            sum(o.position[axis] * weight for o, weight in zip(selected, weights)) / sum(weights)
            for axis in range(3)
        ]
        uncertainty = max(min(o.uncertainty_m for o in selected), 1 / math.sqrt(sum(weights)))
        last = max(o.observed_at for o in selected)
        ttl = self.config.dynamic_ttl_s if dynamic else self.config.static_ttl_s
        status = "stale" if self.as_of - last > ttl else "ok"
        value = {
            "entity_id": entity_id,
            "scene_id": selected[-1].scene_id,
            "position": position,
            "uncertainty_m": uncertainty,
            "coordinate_frame": selected[-1].coordinate_frame,
            "units": "m",
            "last_seen": last,
            "dynamic": dynamic,
        }
        return self._evidence(value, status, [o.observation_id for o in selected], context=context)

    def find(self, scene_id, label=None, color=None, limit=32):
        _text(scene_id, "scene_id")
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("find limit must be between 1 and 128")
        entries, ids = [], []
        for entity_id, facts in sorted(self._tracks.items()):
            observations = self._active(entity_id)
            if not observations or observations[-1].scene_id != scene_id:
                continue
            matches = [
                o
                for o in observations
                if (label is None or o.label == label.lower()) and (color is None or o.color == color.lower())
            ]
            if not matches:
                continue
            position = self.position(entity_id)
            entries.append(
                {
                    "entity_id": entity_id,
                    "label": observations[-1].label,
                    "color": observations[-1].color,
                    "scene_id": scene_id,
                    "state_status": position.status,
                    "last_seen": max(o.observed_at for o in observations),
                }
            )
            ids.extend(o.observation_id for o in matches)
        return self._evidence(
            {
                "entities": entries[:limit],
                "total_matches": len(entries),
                "truncated": len(entries) > limit,
                "count_is_certified": False,
            },
            ids=ids,
            reasons=("Uncertain associations can split/merge real objects; this counts tracks",),
            context=[
                f.observation.observation_id for f in self.state.facts if f.observation.scene_id == scene_id
            ],
        )

    def history(self, entity_id, limit=64):
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("history limit must be between 1 and 128")
        facts = self._tracks.get(entity_id, [])
        values = [
            {**asdict(f.observation), "superseded": f.observation.observation_id in self._inactive}
            for f in facts[-limit:]
        ]
        return self._evidence(
            {"observations": values, "total": len(facts), "truncated": len(facts) > limit},
            "ok" if facts else "unknown",
            [v["observation_id"] for v in values],
        )

    def distance(self, a, b, at=None):
        if at is not None:
            return self.at(at).distance(a, b)
        left, right = self.position(a), self.position(b)
        ids, context = left.evidence_ids + right.evidence_ids, left.context_ids + right.context_ids
        if left.status != "ok" or right.status != "ok":
            return self._evidence(
                None, "unavailable", ids, (f"a={left.status}", f"b={right.status}"), context
            )
        if left.value["scene_id"] != right.value["scene_id"]:
            return self._evidence(None, "cross_scene", ids, context=context)
        if left.value["coordinate_frame"] != right.value["coordinate_frame"]:
            return self._evidence(None, "incompatible_frame", ids, context=context)
        length = math.dist(left.value["position"], right.value["position"])
        uncertainty = left.value["uncertainty_m"] + right.value["uncertainty_m"]
        return self._evidence(
            {
                "distance_m": length,
                "uncertainty_radius_m": uncertainty,
                "distance_bounds_m": [max(0, length - uncertainty), length + uncertainty],
                "coordinate_frame": left.value["coordinate_frame"],
                "units": "m",
            },
            ids=ids,
            context=context,
        )

    def relative(self, observer, facing, subject, at=None):
        if at is not None:
            return self.at(at).relative(observer, facing, subject)
        states = [self.position(uid) for uid in (observer, facing, subject)]
        ids = tuple(uid for result in states for uid in result.evidence_ids)
        context = tuple(uid for result in states for uid in result.context_ids)
        if any(result.status != "ok" for result in states):
            return self._evidence(
                None, "unavailable", ids, tuple(result.status for result in states), context
            )
        if len({result.value["scene_id"] for result in states}) != 1:
            return self._evidence(None, "cross_scene", ids, context=context)
        frames = {result.value["coordinate_frame"] for result in states}
        if len(frames) != 1 or not next(iter(frames)).endswith("ENU"):
            return self._evidence(
                None,
                "incompatible_frame",
                ids,
                ("Horizontal relation requires an explicitly ENU coordinate frame",),
                context,
            )
        origin, target, point = [result.value["position"] for result in states]
        dx, dy = target[0] - origin[0], target[1] - origin[1]
        length = math.hypot(dx, dy)
        heading_uncertainty = states[0].value["uncertainty_m"] + states[1].value["uncertainty_m"]
        if length <= heading_uncertainty:
            return self._evidence(None, "ambiguous", ids, ("Heading baseline is below uncertainty",), context)
        right = ((point[0] - origin[0]) * dy - (point[1] - origin[1]) * dx) / length
        forward = ((point[0] - origin[0]) * dx + (point[1] - origin[1]) * dy) / length
        displacement = math.hypot(point[0] - origin[0], point[1] - origin[1])
        tolerance = (
            states[0].value["uncertainty_m"]
            + states[2].value["uncertainty_m"]
            + displacement * min(1, heading_uncertainty / length)
        )
        horizontal = "uncertain" if abs(right) <= tolerance else "right" if right > 0 else "left"
        return self._evidence(
            {
                "right_m": right,
                "forward_m": forward,
                "side": horizontal,
                "sign_tolerance_m": tolerance,
                "basis": "ENU horizontal observer -> facing",
            },
            "ambiguous" if horizontal == "uncertain" else "ok",
            ids,
            context=context,
        )

    def notes(self, scene_id, contains=None, limit=32):
        _text(scene_id, "scene_id")
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("notes limit must be between 1 and 128")
        records = [
            n
            for n in self.state.notes
            if n.scene_id == scene_id and (contains is None or contains.casefold() in n.text.casefold())
        ]
        return self._evidence(
            {
                "notes": [asdict(n) for n in records[-limit:]],
                "total": len(records),
                "truncated": len(records) > limit,
                "metric_geometry": False,
            },
            ids=[n.note_id for n in records[-limit:]],
        )

    def summary(self):
        statuses = {}
        for uid in self._tracks:
            status = self.position(uid).status
            statuses[status] = statuses.get(status, 0) + 1
        return self._evidence(
            {
                "schema": SCHEMA,
                "tracks": len(self._tracks),
                "observations": len(self.state.facts),
                "resolutions": len(self.state.resolutions),
                "notes": len(self.state.notes),
                "state_statuses": statuses,
                "scenes": sorted(
                    {f.observation.scene_id for f in self.state.facts}
                    | {note.scene_id for note in self.state.notes}
                ),
            },
            ids=[f.observation.observation_id for f in self.state.facts]
            + [note.note_id for note in self.state.notes],
        )


class RevisionConflict(ValueError):
    pass


class WorldMemory:
    def __init__(self, store: EventStore, episode: str, config: WorldConfig | None = None):
        self.store, self.episode = store, _text(episode, "episode")
        event_id = f"world:{episode}:config"
        row = store.connection.execute("SELECT payload FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row:
            self.config = WorldConfig(**json.loads(row[0]))
            if config is not None and config != self.config:
                raise ValueError("Existing world configuration cannot be silently changed")
        else:
            self.config = config or WorldConfig()
            store.append(episode, "world_config", 0, asdict(self.config), event_id=event_id)

    def snapshot(self, as_of, revision=None):
        revision = self.store.version if revision is None else revision
        if type(revision) is not int or not 0 <= revision <= self.store.version:
            raise ValueError("Snapshot revision must exist in the event store")
        facts, patches, notes = [], [], []
        for event in self.store.events(self.episode, as_of, revision):
            data = event["payload"]
            if event["kind"] == "world_observation":
                facts.append(
                    EntityFact(
                        data["entity_id"],
                        Observation(**data["observation"]),
                        event["seq"],
                        data["association"],
                    )
                )
            elif event["kind"] == "world_resolution":
                patches.append(Resolution(**data, revision=event["seq"]))
            elif event["kind"] == "world_note":
                notes.append(SceneNote(**data, revision=event["seq"]))
        return WorldView(WorldState(tuple(facts), tuple(patches), tuple(notes)), self.config, as_of, revision)

    def _associate(self, observation):
        if observation.instance_key is not None:
            return "e_" + _stable_id(
                self.episode, observation.scene_id, "key", observation.instance_key
            ), "key"
        if observation.position is None:
            return "e_" + _stable_id(
                self.episode, observation.scene_id, observation.observation_id
            ), "new_non_metric"
        # Only information available by processing time and captured no later than this observation.
        view = self.snapshot(observation.available_at)
        prior = WorldState(
            tuple(f for f in view.state.facts if f.observation.observed_at <= observation.observed_at),
            view.state.resolutions,
            view.state.notes,
        )
        # Resolutions may reference excluded later captures; omit such patches for association.
        known = {f.observation.observation_id for f in prior.facts}
        prior = WorldState(
            prior.facts,
            tuple(p for p in prior.resolutions if {*p.superseded_ids, *p.replacement_ids} <= known),
            prior.notes,
        )
        view = WorldView(prior, self.config, observation.available_at, view.revision)
        candidates = []
        for entity_id in view._tracks:
            active = view._active(entity_id)
            last = active[-1] if active else None
            if (
                last is None
                or last.scene_id != observation.scene_id
                or last.label != observation.label
                or last.color != observation.color
                or last.dynamic != observation.dynamic
                or last.frame_id == observation.frame_id
            ):
                continue
            estimate = view.position(entity_id)
            if estimate.status != "ok" or estimate.value["coordinate_frame"] != observation.coordinate_frame:
                continue
            distance = math.dist(estimate.value["position"], observation.position)
            gate = self.config.innovation_sigma * (
                observation.uncertainty_m + estimate.value["uncertainty_m"]
            )
            if observation.dynamic:
                delta = observation.observed_at - estimate.value["last_seen"]
                gate += min(self.config.max_dynamic_speed_mps * delta, self.config.association_margin_m)
            if distance <= gate:
                candidates.append((distance, entity_id))
        candidates.sort()
        if candidates and (
            len(candidates) == 1 or candidates[1][0] - candidates[0][0] > self.config.association_margin_m
        ):
            return candidates[0][1], "metric_gate"
        return "e_" + _stable_id(self.episode, observation.scene_id, observation.observation_id), (
            "new_ambiguous_association" if candidates else "new_metric"
        )

    def observe(self, observation: Observation):
        event_id = f"world:{self.episode}:observation:{observation.observation_id}"
        try:
            self.store.connection.execute("BEGIN IMMEDIATE")
            prior = self.store.connection.execute(
                "SELECT payload FROM events WHERE event_id=?", (event_id,)
            ).fetchone()
            if prior:
                data = json.loads(prior[0])
                if data["observation"] != json.loads(json.dumps(asdict(observation))):
                    raise ValueError("Observation ID cannot overwrite original evidence")
                self.store.connection.commit()
                return data["entity_id"]
            entity_id, association = self._associate(observation)
            self.store.append(
                self.episode,
                "world_observation",
                observation.observed_at,
                {"entity_id": entity_id, "association": association, "observation": asdict(observation)},
                available_at=observation.available_at,
                event_id=event_id,
            )
            return entity_id
        except Exception:
            self.store.connection.rollback()
            raise

    def add_note(self, *, note_id, scene_id, frame_id, observed_at, available_at, source, text):
        note = SceneNote(note_id, scene_id, frame_id, observed_at, available_at, source, text, 0)
        data = asdict(note)
        data.pop("revision")
        return self.store.append(
            self.episode,
            "world_note",
            observed_at,
            data,
            available_at=available_at,
            event_id=f"world:{self.episode}:note:{note_id}",
        )

    def resolve(
        self,
        *,
        resolution_id,
        entity_id,
        scene_id,
        timestamp,
        superseded_ids,
        replacement_ids,
        reason,
        expected_revision,
    ):
        patch = Resolution(
            resolution_id,
            entity_id,
            scene_id,
            timestamp,
            tuple(superseded_ids),
            tuple(replacement_ids),
            reason,
            0,
        )
        try:
            self.store.connection.execute("BEGIN IMMEDIATE")
            if self.store.version != expected_revision:
                raise RevisionConflict("World revision changed; rebuild and validate the proposal")
            view = self.snapshot(timestamp)
            candidate = WorldView(
                WorldState(
                    view.state.facts,
                    view.state.resolutions
                    + (Resolution(**{**asdict(patch), "revision": expected_revision + 1}),),
                    view.state.notes,
                ),
                self.config,
                timestamp,
                expected_revision + 1,
            )
            if candidate.position(entity_id).status != "ok":
                raise ValueError("Resolution must replay to one fresh, compatible metric state")
            data = asdict(patch)
            data.pop("revision")
            return self.store.append(
                self.episode,
                "world_resolution",
                timestamp,
                data,
                event_id=f"world:{self.episode}:resolution:{resolution_id}",
            )
        except Exception:
            self.store.connection.rollback()
            raise
