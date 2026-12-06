from dataclasses import replace

import pytest

from uav_codemem.store import EventStore
from uav_codemem.world_memory import Observation, RevisionConflict, WorldConfig, WorldMemory


@pytest.fixture
def memory(tmp_path):
    store = EventStore(tmp_path / "world.sqlite")
    yield WorldMemory(store, "flight")
    store.close()


def observation(uid="o1", t=0, position=(0, 0, 0), key="object", **kwargs):
    fields = {
        "observation_id": uid,
        "scene_id": "scene-A",
        "frame_id": uid,
        "observed_at": t,
        "available_at": t,
        "source": "synthetic-test",
        "label": "cube",
        "confidence": 0.9,
        "position": position,
        "uncertainty_m": 0.1,
        "coordinate_frame": "scene-A:ENU",
        "units": "m",
        "instance_key": key,
    }
    fields.update(kwargs)
    return Observation(**fields)


def test_conflict_is_not_silently_averaged(memory):
    uid = memory.observe(observation())
    assert memory.observe(observation("o2", 1, (50, 0, 0))) == uid
    result = memory.snapshot(1).position(uid)
    assert result.status == "ambiguous" and result.value is None
    assert result.evidence_ids == ("o1", "o2")
    assert memory.snapshot(0).position(uid).value["position"] == [0, 0, 0]


def test_resolution_replays_and_retains_original_evidence(memory):
    uid = memory.observe(observation())
    memory.observe(observation("o2", 1, (50, 0, 0)))
    revision = memory.store.version
    memory.resolve(
        resolution_id="fix1",
        entity_id=uid,
        scene_id="scene-A",
        timestamp=2,
        superseded_ids=["o1"],
        replacement_ids=["o2"],
        reason="Replayed depth evidence",
        expected_revision=revision,
    )
    view = memory.snapshot(2)
    assert view.position(uid).status == "ok"
    assert view.position(uid).value["position"] == [50, 0, 0]
    assert "o1" in view.position(uid).context_ids
    assert view.history(uid).value["observations"][0]["superseded"]
    assert view.position(uid, at=1).status == "ambiguous"
    assert memory.snapshot(2, revision).position(uid).status == "ambiguous"


@pytest.mark.parametrize(
    "change", ["wrong_scene", "unknown", "stale_revision", "still_conflicting", "future"]
)
def test_invalid_resolution_never_commits(memory, change):
    uid = memory.observe(observation())
    memory.observe(observation("o2", 1, (50, 0, 0)))
    revision = memory.store.version
    kwargs = {
        "resolution_id": "bad",
        "entity_id": uid,
        "scene_id": "scene-A",
        "timestamp": 2,
        "superseded_ids": ["o1"],
        "replacement_ids": ["o2"],
        "reason": "test",
        "expected_revision": revision,
    }
    if change == "wrong_scene":
        kwargs["scene_id"] = "scene-B"
    elif change == "unknown":
        kwargs["replacement_ids"] = ["invented"]
    elif change == "stale_revision":
        kwargs["expected_revision"] = revision - 1
    elif change == "still_conflicting":
        memory.observe(observation("o3", 1.5, (100, 0, 0)))
        revision = memory.store.version
        kwargs["expected_revision"] = revision
    else:
        kwargs["timestamp"] = 0
    with pytest.raises((ValueError, RevisionConflict)):
        memory.resolve(**kwargs)
    assert memory.store.version == revision


def test_delayed_arrival_and_future_queries(memory):
    uid = memory.observe(observation(available_at=5))
    assert memory.snapshot(4).position(uid).status == "unknown"
    assert memory.snapshot(5).position(uid).status == "ok"
    with pytest.raises(ValueError, match="future"):
        memory.snapshot(5).position(uid, at=6)


def test_duplicate_id_is_idempotent_and_immutable(memory):
    item = observation()
    uid = memory.observe(item)
    revision = memory.store.version
    assert memory.observe(item) == uid and memory.store.version == revision
    with pytest.raises(ValueError, match="overwrite"):
        memory.observe(replace(item, position=(2, 0, 0)))
    assert memory.store.version == revision


def test_scene_and_episode_identity_isolation(memory):
    first = memory.observe(observation())
    other = memory.observe(observation("b1", scene_id="scene-B", coordinate_frame="scene-B:ENU"))
    assert first != other
    assert memory.snapshot(0).distance(first, other).status == "cross_scene"
    second_episode = WorldMemory(memory.store, "second-flight")
    assert second_episode.snapshot(0).find("scene-A").value["total_matches"] == 0


def test_auto_association_conservative_and_frame_scoped(memory):
    first = memory.observe(observation(key=None))
    second = memory.observe(observation("o2", 1, (0.2, 0, 0), key=None))
    assert first == second
    other_frame = memory.observe(observation("o3", 2, (0.2, 0, 0), key=None, coordinate_frame="other:ENU"))
    assert other_frame != first
    distant = memory.observe(observation("o4", 3, (100, 0, 0), key=None))
    assert distant != first


def test_two_same_frame_detections_not_collapsed(memory):
    first = memory.observe(observation(key=None, frame_id="same"))
    second = memory.observe(observation("o2", position=(0.01, 0, 0), key=None, frame_id="same"))
    assert first != second


def test_ambiguous_association_creates_new_track(memory):
    a = memory.observe(observation("a", position=(-0.2, 0, 0), key="a"))
    b = memory.observe(observation("b", position=(0.2, 0, 0), key="b"))
    c = memory.observe(observation("c", 1, position=(0, 0, 0), key=None))
    assert c not in {a, b}


def test_late_old_capture_cannot_associate_using_future_capture(memory):
    later = memory.observe(observation("later", 10, key=None))
    older = memory.observe(observation("older", 1, key=None, available_at=11))
    assert older != later


def test_dynamic_history_and_staleness(memory):
    uid = memory.observe(observation(dynamic=True))
    memory.observe(observation("o2", 1, (3, 0, 0), dynamic=True))
    view = memory.snapshot(2)
    assert view.position(uid).value["position"] == [3, 0, 0]
    assert view.position(uid, at=0).value["position"] == [0, 0, 0]
    assert memory.snapshot(7).position(uid).status == "stale"
    assert len(view.history(uid).value["observations"]) == 2


def test_dynamic_same_time_conflict_and_speed_outlier(memory):
    uid = memory.observe(observation(dynamic=True))
    memory.observe(observation("o2", 0, (10, 0, 0), dynamic=True))
    assert memory.snapshot(0).position(uid).status == "ambiguous"
    other = memory.observe(observation("other", 1, (0, 0, 0), key="other", dynamic=True))
    memory.observe(observation("fast", 2, (200, 0, 0), key="other", dynamic=True))
    assert memory.snapshot(2).position(other).status == "ambiguous"


def test_distance_relative_and_provenance(memory):
    a = memory.observe(observation("a", position=(0, 0, 0), key="a"))
    b = memory.observe(observation("b", position=(0, 5, 0), key="b"))
    c = memory.observe(observation("c", position=(3, 0, 0), key="c"))
    view = memory.snapshot(0)
    distance = view.distance(a, b)
    assert distance.value["distance_m"] == 5 and set(distance.evidence_ids) == {"a", "b"}
    assert distance.value["distance_bounds_m"][0] < 5 < distance.value["distance_bounds_m"][1]
    relation = view.relative(a, b, c)
    assert relation.status == "ok" and relation.value["side"] == "right"
    assert set(relation.evidence_ids) == {"a", "b", "c"}
    assert memory.snapshot(61).distance(a, b).value is None


def test_non_metric_memory_never_fabricates_coordinates(memory):
    uid = memory.observe(observation(position=None, uncertainty_m=None, coordinate_frame=None, units=None))
    assert memory.snapshot(0).position(uid).status == "non_metric"
    assert memory.snapshot(0).position(uid).value is None
    assert memory.snapshot(0).find("scene-A").value["total_matches"] == 1


def test_mixed_coordinate_frames_are_not_fused(memory):
    uid = memory.observe(observation())
    memory.observe(observation("o2", 1, coordinate_frame="other:ENU"))
    assert memory.snapshot(1).position(uid).status == "incompatible_frame"


def test_zero_confidence_does_not_divide_by_zero(tmp_path):
    store = EventStore(tmp_path / "zero.sqlite")
    memory = WorldMemory(store, "flight", WorldConfig(min_confidence=0))
    uid = memory.observe(observation(confidence=0))
    assert memory.snapshot(0).position(uid).status == "low_confidence"
    store.close()


def test_note_provenance_no_absence_claim(memory):
    memory.add_note(
        note_id="note1",
        scene_id="scene-A",
        frame_id="f1",
        observed_at=1,
        available_at=2,
        source="vlm_estimate",
        text="A bridge is visible; metric geometry unknown",
    )
    assert memory.snapshot(1).notes("scene-A").value["total"] == 0
    result = memory.snapshot(2).notes("scene-A", contains="bridge")
    assert result.evidence_ids == ("note1",) and not result.value["metric_geometry"]


def test_restart_and_configuration_immutability(tmp_path):
    filename = tmp_path / "world.sqlite"
    store = EventStore(filename)
    memory = WorldMemory(store, "flight")
    uid = memory.observe(observation())
    store.close()
    store = EventStore(filename)
    assert WorldMemory(store, "flight").snapshot(0).position(uid).status == "ok"
    with pytest.raises(ValueError, match="configuration"):
        WorldMemory(store, "flight", WorldConfig(dynamic_ttl_s=99))
    store.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"position": (float("nan"), 0, 0)},
        {"confidence": 2},
        {"confidence": True},
        {"uncertainty_m": 0},
        {"units": "cm"},
        {"coordinate_frame": None},
        {"available_at": -1},
        {"scene_id": ""},
        {"dynamic": "false"},
    ],
)
def test_observation_validation(kwargs):
    with pytest.raises((ValueError, TypeError)):
        observation(**kwargs)
