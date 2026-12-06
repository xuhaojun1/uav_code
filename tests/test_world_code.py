import hashlib
import json
from dataclasses import asdict

import pytest

from uav_codemem.store import EventStore
from uav_codemem.world_code import WorldProgramError, compile_world, load_world, run_world_program
from uav_codemem.world_memory import Observation, WorldMemory


@pytest.fixture
def world(tmp_path):
    store = EventStore(tmp_path / "world.sqlite")
    memory = WorldMemory(store, "test")
    ids = []
    for uid, label, position in (
        ("a", "bridge", (0, 0, 0)),
        ("b", "building", (0, 5, 0)),
        ("c", "car", (3, 0, 0)),
    ):
        ids.append(
            memory.observe(
                Observation(
                    uid,
                    "scene",
                    uid,
                    0,
                    0,
                    "synthetic-test",
                    label,
                    0.9,
                    position,
                    0.1,
                    "scene:ENU",
                    "m",
                    uid,
                )
            )
        )
    yield memory, ids
    store.close()


def test_typed_executable_code_roundtrip(world, tmp_path):
    memory, ids = world
    view = memory.snapshot(0)
    manifest = compile_world(view, tmp_path / "compiled")
    source = (tmp_path / "compiled/world.py").read_text()
    assert "EntityFact(" in source and "Observation(" in source and "WORLD = WorldView" in source
    assert manifest["model_generated"] is False
    loaded = load_world(tmp_path / "compiled")
    assert loaded.summary().to_dict() == view.summary().to_dict()
    for uid in ids:
        assert loaded.position(uid).to_dict() == view.position(uid).to_dict()
        assert loaded.history(uid).to_dict() == view.history(uid).to_dict()
    assert loaded.relative(*ids).to_dict() == view.relative(*ids).to_dict()


def test_deterministic_compilation_and_no_overwrite(world, tmp_path):
    memory, _ = world
    first = compile_world(memory.snapshot(0), tmp_path / "a")
    second = compile_world(memory.snapshot(0), tmp_path / "b")
    assert first == second
    with pytest.raises(FileExistsError):
        compile_world(memory.snapshot(0), tmp_path / "a")


@pytest.mark.parametrize("filename", ["state.json", "world.py"])
def test_modified_artifact_rejected_before_execution(world, tmp_path, filename):
    memory, _ = world
    folder = tmp_path / "artifact"
    compile_world(memory.snapshot(0), folder)
    (folder / filename).write_text("raise RuntimeError('never execute')")
    with pytest.raises(ValueError, match="hash"):
        load_world(folder)


def test_rehashed_arbitrary_python_still_rejected(world, tmp_path):
    memory, _ = world
    folder = tmp_path / "artifact"
    compile_world(memory.snapshot(0), folder)
    source = b"raise RuntimeError('never execute')\n"
    (folder / "world.py").write_bytes(source)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["code_sha256"] = hashlib.sha256(source).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="trusted compiler"):
        load_world(folder)


def test_code_strings_are_data_not_instructions(world, tmp_path):
    memory, _ = world
    text = "'); __import__('os').system('false'); #"
    memory.add_note(
        note_id="malicious-text",
        scene_id="scene",
        frame_id="f1",
        observed_at=1,
        available_at=1,
        source="untrusted-video-text",
        text=text,
    )
    folder = tmp_path / "artifact"
    compile_world(memory.snapshot(1), folder)
    assert load_world(folder).notes("scene").value["notes"][0]["text"] == text


def test_query_selects_entities_then_computes_with_evidence(world):
    memory, _ = world
    code = """bridges = mem.find('scene', label='bridge')
buildings = mem.find('scene', label='building')
a = bridges['value']['entities'][0]['entity_id']
b = buildings['value']['entities'][0]['entity_id']
distance = mem.distance(a, b)
ReturnEvidence(distance)
"""
    result = run_world_program(code, memory.snapshot(0))
    assert result["evidence"]["value"]["distance_m"] == 5
    assert set(result["evidence"]["evidence_ids"]) == {"a", "b"}
    assert set(result["evidence"]["context_ids"]) == {"a", "b", "c"}
    assert len(result["calls"]) == 3 and result["fallback"] is False


def test_empty_find_does_not_fabricate_entity(world):
    memory, _ = world
    result = run_world_program(
        "r = mem.find('scene', label='airplane')\nReturnEvidence(r)", memory.snapshot(0)
    )
    assert result["evidence"]["value"]["total_matches"] == 0
    assert result["evidence"]["evidence_ids"] == ()


@pytest.mark.parametrize(
    "code",
    [
        "import os\nr = mem.summary()\nReturnEvidence(r)",
        "for x in [1]:\n    x = 2\nReturnEvidence(x)",
        "r = mem.summary()\nReturnEvidence(1)",
        "ReturnEvidence({'value': 5, 'evidence_ids': ['a']})",
        "r = mem.summary()\nprint(r)",
        "r = mem.summary()\nReturnEvidence(r)\nr = 1",
        "ReturnEvidence(mem.__class__())",
        "r = mem.store()\nReturnEvidence(r)",
        "r = eval('1')\nReturnEvidence(r)",
        "r = mem.summary()\nr.value = 1\nReturnEvidence(r)",
        "mem = 1\nReturnEvidence(mem)",
        "ReturnEvidence = 1\nReturnEvidence(ReturnEvidence)",
        "r = mem.summary(**x)\nReturnEvidence(r)",
        "r = mem.summary()\nReturnEvidence(r, r)",
        "r = mem.summary()\nReturnEvidence(r.value)",
        "r = mem.position('missing', at=1)\nReturnEvidence(r)",
        "r = mem.find('scene', limit=999)\nReturnEvidence(r)",
        "r = mem.find('scene')\nx = r['value']['entities'][999]\nReturnEvidence(r)",
    ],
)
def test_unsafe_or_invalid_queries_rejected(world, code):
    memory, _ = world
    with pytest.raises(WorldProgramError):
        run_world_program(code, memory.snapshot(0))


def test_program_size_and_call_limits(world):
    memory, _ = world
    with pytest.raises(WorldProgramError, match="8192"):
        run_world_program("x" * 8193, memory.snapshot(0))
    code = "\n".join(f"x{i} = mem.summary()" for i in range(13)) + "\nReturnEvidence(x12)"
    with pytest.raises(WorldProgramError, match="12 memory"):
        run_world_program(code, memory.snapshot(0))


def test_query_cells_isolated_and_data_not_mutated(world):
    memory, _ = world
    view = memory.snapshot(0)
    before = asdict(view.state)
    run_world_program("r = mem.summary()\nReturnEvidence(r)", view)
    with pytest.raises(WorldProgramError):
        run_world_program("ReturnEvidence(r)", view)
    assert asdict(view.state) == before


def test_future_query_context_cannot_support_an_earlier_result(world):
    memory, ids = world
    code = f"catalog = mem.find('scene')\nstate = mem.position({ids[0]!r}, at=0)\nReturnEvidence(state)"
    with pytest.raises(WorldProgramError, match="Mixed knowledge"):
        run_world_program(code, memory.snapshot(1))
