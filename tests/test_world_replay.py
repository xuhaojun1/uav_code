import json

import numpy as np
import pytest

from uav_codemem.demo import synthetic_frames
from uav_codemem.store import EventStore
from uav_codemem.world_code import load_world
from uav_codemem.world_memory import WorldMemory
from uav_codemem.world_replay import ingest_world_frame, replay_world


def test_sensor_replay_typed_memory_not_benchmark(tmp_path):
    frames = synthetic_frames(tmp_path / "frames")
    output = tmp_path / "run"
    summary = replay_world(frames, output)
    assert summary["frames"] == 4 and summary["rejected"] == 0
    assert summary["memory"]["value"]["tracks"] == 2
    assert summary["memory"]["value"]["observations"] == 6
    assert summary["memory"]["value"]["state_statuses"] == {"ok": 1, "stale": 1}
    assert summary["code_data_roundtrip_equal"] and summary["query_probes"] == 4
    assert not summary["benchmark_claim"] and summary["api_requests"] == 0
    assert len(list((output / "revisions").glob("*/world.py"))) == 4
    source = json.loads((output / "raw_observations.jsonl").read_text().splitlines()[0])
    assert source["detections"] == frames[0]["detections"]
    assert load_world(output / "artifact").summary().value["tracks"] == 2
    with pytest.raises(FileExistsError):
        replay_world(frames, output)


def test_replay_non_metric_failure_keeps_raw_evidence(tmp_path):
    frames = synthetic_frames(tmp_path / "frames")[:1]
    frames[0]["pose_source"] = "unknown"
    frames[0]["detections"][0]["p_world"] = [100, 100, 100]  # untrusted field must not be used
    output = tmp_path / "run"
    summary = replay_world(frames, output)
    assert summary["memory"]["value"]["tracks"] == 2 and summary["rejected"] == 2
    assert summary["non_metric_observations"] == 2 and summary["metric_observations"] == 0
    assert summary["memory"]["value"]["notes"] == 1
    assert "p_world" in (output / "raw_observations.jsonl").read_text()


def test_detector_xyz_ignored_and_depth_is_required(tmp_path):
    frame = synthetic_frames(tmp_path / "frames")[0]
    for detection in frame["detections"]:
        detection["p_world"] = [999, 999, 999]
    store = EventStore(tmp_path / "memory.sqlite")
    memory = WorldMemory(store, "test")
    result = ingest_world_frame(memory, frame)
    assert not result["rejected"]
    for uid in result["entity_ids"]:
        assert max(memory.snapshot(0).position(uid).value["position"]) < 100
    store.close()


def test_uint8_depth_never_becomes_metric_geometry(tmp_path):
    frame = synthetic_frames(tmp_path / "frames")[0]
    frame["depth_array"] = np.full((240, 320), 10, dtype=np.uint8)
    output = tmp_path / "run"
    summary = replay_world([frame], output)
    assert summary["memory"]["value"]["tracks"] == 2 and summary["rejected"] == 2
    assert summary["retained_non_metric"] == 2
    assert "depth_array_record" in (output / "raw_observations.jsonl").read_text()


def test_unsorted_availability_rejected_without_overwriting(tmp_path):
    frames = synthetic_frames(tmp_path / "frames")[:2]
    frames[0]["available_at"] = 5
    frames[1]["available_at"] = 3
    with pytest.raises(ValueError, match="availability order"):
        replay_world(frames, tmp_path / "run")
    assert (tmp_path / "run/raw_observations.jsonl").exists()


def test_empty_replay_is_explicit(tmp_path):
    summary = replay_world([], tmp_path / "run")
    assert summary["frames"] == 0 and summary["query_probes"] == 0
    assert summary["memory"]["value"]["tracks"] == 0
