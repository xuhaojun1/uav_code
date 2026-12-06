import json

from uav_codemem.store import EventStore
from uav_codemem.world_agent import ask_world
from uav_codemem.world_memory import Observation, WorldMemory


def test_model_queries_but_cannot_modify_state(tmp_path):
    store = EventStore(tmp_path / "world.sqlite")
    memory = WorldMemory(store, "test")
    uid = memory.observe(
        Observation(
            "o1", "scene", "f1", 0, 0, "test", "bridge", 0.9, (0, 0, 0), 1, "scene:ENU", "m", "bridge"
        )
    )
    revision = store.version
    prompts = []

    def generate(messages):
        prompts.append(json.loads(messages[1]["content"].split("\n", 1)[1]))
        return {"text": f"s = mem.position({uid!r})\nReturnEvidence(s)", "usage": {"completion_tokens": 10}}

    result = ask_world("Where was the bridge?", memory.snapshot(0), generate)
    assert result["status"] == "completed" and result["requests"] == 1
    assert result["result"]["evidence"]["evidence_ids"] == ("o1",)
    assert store.version == revision and not result["state_modified"]
    assert "memory_index" in prompts[0] and "ground_truth" not in prompts[0]
    store.close()


def test_model_protocol_repair_no_answer_feedback(tmp_path):
    store = EventStore(tmp_path / "world.sqlite")
    memory = WorldMemory(store, "test")
    replies = iter(["ReturnEvidence(5)", "s = mem.summary()\nReturnEvidence(s)"])
    seen = []

    def generate(messages):
        seen.append(list(messages))
        return {"text": next(replies)}

    result = ask_world("Show the memory diagnostics", memory.snapshot(0), generate)
    assert result["status"] == "completed" and result["requests"] == 2
    assert [trace["status"] for trace in result["attempts"]] == ["invalid", "valid"]
    assert "QUERY_REPAIR_DATA_JSON" in seen[1][-1]["content"]
    assert "ground_truth" not in seen[1][-1]["content"]
    store.close()


def test_model_failures_do_not_fall_back_to_template(tmp_path):
    store = EventStore(tmp_path / "world.sqlite")
    world = WorldMemory(store, "test").snapshot(0)
    result = ask_world("Anything", world, lambda _: {"text": "import os\nReturnEvidence(5)"})
    assert result["status"] == "failed" and result["requests"] == 2 and not result["fallback"]
    store.close()
