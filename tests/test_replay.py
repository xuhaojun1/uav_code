import argparse

from uav_codemem.cli import process_frames
from uav_codemem.demo import synthetic_frames
from uav_codemem.store import EventStore


def test_projected_sensor_replay(tmp_path):
    frames = synthetic_frames(tmp_path / "frames")
    args = argparse.Namespace(
        episode="demo",
        command="demo",
        code_endpoint=None,
        vision_endpoint=None,
        task="Find red car",
        label="car",
        color="red",
        east_of_bridge=False,
    )
    summary = process_frames(frames, tmp_path, args)
    assert summary["steps"] == 4
    assert summary["memory"]["entity_count"] == 2
    assert summary["decision_counts"] == {"inspect": 2, "approach": 2}
    assert summary["code_sources"] == {"template": 4}
    assert not summary["benchmark_claim"]


def test_delayed_replay_decisions_remain_causal(tmp_path):
    frames = synthetic_frames(tmp_path / "frames")
    for frame in frames:
        frame["available_at"] = frame["timestamp"] + 2
    args = argparse.Namespace(
        episode="delayed",
        command="replay",
        code_endpoint=None,
        vision_endpoint=None,
        task="Find red car",
        label="car",
        color="red",
        east_of_bridge=False,
    )
    summary = process_frames(frames, tmp_path, args)
    assert summary["memory"]["entity_count"] == 2
    store = EventStore(tmp_path / "memory.sqlite")
    assert not any(event["kind"] == "decision" for event in store.events("delayed", 1))
    assert sum(event["kind"] == "decision" for event in store.events("delayed", 2)) == 1
    store.close()
