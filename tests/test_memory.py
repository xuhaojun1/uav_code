import numpy as np
import pytest

from uav_codemem.memory import Memory
from uav_codemem.store import EventStore


@pytest.fixture
def memory(tmp_path):
    store = EventStore(tmp_path / "memory.sqlite")
    yield Memory(store, "flight-A")
    store.close()


def observe(
    memory,
    timestamp=0.0,
    color="red",
    position=(5.0, 10.0, 2.0),
    frame_id="f0",
    camera=(0.0, 0.0, 10.0),
    **kwargs,
):
    return memory.observe_entity(
        timestamp,
        label="car",
        color=color,
        p_world=position,
        confidence=0.9,
        frame_id=frame_id,
        camera_position=camera,
        dynamic=True,
        **kwargs,
    )


def ego(memory, timestamp=0):
    t = np.eye(4)
    t[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    t[:3, 3] = [0, 0, 10]
    memory.append("ego", timestamp, {"position": [0, 0, 10], "world_from_camera": t.tolist()})


def test_future_position_and_attribute_never_leak(memory):
    entity_id = observe(memory)
    memory.append(
        "entity",
        10,
        {
            "id": entity_id,
            "label": "car",
            "color": "blue",
            "p_world": [15, 15, 2],
            "confidence": 0.9,
            "uncertainty_m": 1.0,
            "dynamic": True,
            "track_id": None,
            "footprint": None,
            "camera_position": [3, 0, 10],
            "frame_id": "f1",
        },
    )
    past = memory.snapshot(1).entity(entity_id)
    assert past["color"] == "red"
    assert past["p_world"] == [5.0, 10.0, 2.0]
    assert past["evidence_frames"] == ["f0"]
    assert memory.snapshot(10).entity(entity_id)["color"] == "blue"


def test_arrival_time_and_version(memory):
    entity_id = observe(memory, available_at=5.0)
    assert memory.snapshot(4).find() == []
    assert memory.snapshot(5).entity(entity_id)
    version = memory.store.version
    observe(memory, timestamp=6, frame_id="f1", position=(40, 40, 2))
    assert len(memory.snapshot(10, version).find()) == 1
    assert len(memory.snapshot(10).find()) == 2


def test_episode_isolation(memory):
    observe(memory)
    other = Memory(memory.store, "flight-B")
    assert other.snapshot(100).find() == []


def test_delayed_observations_associate_without_future_capture(memory):
    first = observe(memory, timestamp=0, available_at=5)
    second = observe(memory, timestamp=1, available_at=6, frame_id="f1")
    assert first == second
    assert memory.snapshot(5).entity(first)["observation_count"] == 1
    assert memory.snapshot(6).entity(first)["observation_count"] == 2
    # A late older observation may not associate through a future capture.
    later = observe(memory, timestamp=10, available_at=10, position=(50, 50, 2), frame_id="f2")
    older = observe(memory, timestamp=2, available_at=11, position=(50, 50, 2), frame_id="f3")
    assert older != later


def test_snapshot_is_read_only_from_caller(memory):
    entity_id = observe(memory)
    entity = memory.snapshot(2).entity(entity_id)
    entity["p_world"][0] = 999
    assert memory.snapshot(2).entity(entity_id)["p_world"][0] == 5


def test_confirmation_requires_independent_camera_baseline(memory):
    entity_id = observe(memory)
    observe(memory, timestamp=1, frame_id="f1")
    assert not memory.snapshot(1).confirmed(entity_id)
    observe(memory, timestamp=2, frame_id="f2", camera=(2, 0, 10))
    assert memory.snapshot(2).confirmed(entity_id)
    assert memory.snapshot(8).stale(entity_id)


def test_duplicate_frame_not_independent(memory):
    entity_id = observe(memory)
    observe(memory, timestamp=1, frame_id="f0", camera=(2, 0, 10))
    assert not memory.snapshot(1).confirmed(entity_id)


def test_events_survive_restart(tmp_path):
    store = EventStore(tmp_path / "events.db")
    memory = Memory(store, "episode")
    observe(memory)
    store.close()
    reopened = EventStore(tmp_path / "events.db")
    assert len(Memory(reopened, "episode").snapshot(10).find()) == 1
    reopened.close()


def test_event_id_cannot_overwrite(memory):
    seq = memory.append("task", 0, {"stage": 1}, event_id="same")
    assert memory.append("task", 0, {"stage": 1}, event_id="same") == seq
    with pytest.raises(ValueError, match="overwritten"):
        memory.append("task", 0, {"stage": 2}, event_id="same")


@pytest.mark.parametrize("timestamp,available", [(float("nan"), 1), (-1, 0), (2, 1)])
def test_bad_event_times(memory, timestamp, available):
    with pytest.raises(ValueError):
        memory.append("task", timestamp, {}, available_at=available)


def test_coverage_changes_frontier_and_negatives_expire(memory):
    ego(memory)
    first = memory.snapshot(0).frontier(max_distance_m=20)
    memory.append("coverage", 1, {"cell": first["cell"], "quality": 1.0})
    assert memory.snapshot(1).frontier(max_distance_m=20)["cell"] != first["cell"]
    view = memory.snapshot(1)
    region = {"xmin": 10.0, "xmax": 10.0, "ymin": 0.0, "ymax": 10.0}
    before = view.frontier(region=region, label="car", max_distance_m=20)
    memory.append("negative", 2, {"cell": before["cell"], "quality": 1.0, "label": "car", "ttl_s": 5})
    assert (
        memory.snapshot(2).frontier(region=region, label="car", max_distance_m=20)["cell"] != before["cell"]
    )
    assert (
        memory.snapshot(8).frontier(region=region, label="car", max_distance_m=20)["cell"] == before["cell"]
    )
