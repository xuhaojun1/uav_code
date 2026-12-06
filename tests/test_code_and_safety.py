import numpy as np
import pytest

from uav_codemem.agent import template_program
from uav_codemem.code_runtime import CodeRuntime, ProgramError
from uav_codemem.memory import Memory
from uav_codemem.safety import ActionValidator
from uav_codemem.store import EventStore


@pytest.fixture
def memory(tmp_path):
    store = EventStore(tmp_path / "events.db")
    memory = Memory(store, "flight")
    t = np.eye(4)
    t[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    t[:3, 3] = [0, 0, 10]
    memory.append("ego", 0, {"position": [0, 0, 10], "world_from_camera": t.tolist()})
    yield memory
    store.close()


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "open('/tmp/x','w')",
        "mem.__class__",
        "mem.store.close()",
        "while True:\n    pass",
        "x = 2 ** 1000000",
        "x = 'a' * 1000000000",
        "for i in range(1000000):\n    pass",
        "mem = {}",
        "x = [i for i in range(5)]",
        "exec('print(1)')",
        "x = ().__class__.__bases__",
    ],
)
def test_reject_unsafe_or_unbounded_code(memory, code):
    with pytest.raises((ProgramError, KeyError, TypeError)):
        CodeRuntime().run(code, memory.snapshot(0))


def test_stateful_task_program(memory):
    runtime = CodeRuntime()
    program = 'task["count"] = 1\nReturnDecision({"kind":"hold"})'
    runtime.run(program, memory.snapshot(0))
    result = runtime.run(
        'task["count"] = task["count"] + 1\nReturnDecision({"kind":"report","status":"uncertain","reason":"test","count":task["count"]})',
        memory.snapshot(0),
    )
    assert result["decision"]["count"] == 2


def test_return_exactly_once(memory):
    with pytest.raises(ProgramError):
        CodeRuntime().run(
            'ReturnDecision({"kind":"hold"})\nReturnDecision({"kind":"hold"})', memory.snapshot(0)
        )


@pytest.mark.parametrize(
    "decision", [{}, {"kind": "fly"}, {"kind": "inspect"}, {"kind": "search", "waypoint": [1, 2]}]
)
def test_malformed_decision_rejected(memory, decision):
    with pytest.raises(ProgramError):
        CodeRuntime().run(f"ReturnDecision({decision!r})", memory.snapshot(0))


def test_missing_temporal_reference_holds(memory):
    result = CodeRuntime().run(template_program(east_of_last_bridge=True), memory.snapshot(0))
    assert result["decision"]["kind"] == "hold"


def test_template_searches_without_target(memory):
    result = CodeRuntime().run(template_program(), memory.snapshot(0))
    assert result["decision"]["kind"] == "search"


def test_unknown_entity_and_geofence_rejected(memory):
    validator = ActionValidator()
    view = memory.snapshot(0)
    assert not validator.validate({"kind": "approach", "entity_id": "invented"}, view)["accepted"]
    assert not validator.validate({"kind": "search", "waypoint": [999, 0, 10]}, view)["accepted"]
    assert not validator.validate({"kind": "report", "status": "found", "entity_id": "invented"}, view)[
        "accepted"
    ]


def test_json_get_is_bounded_and_available(memory):
    result = CodeRuntime().run(
        "x = {'kind':'hold'}\nReturnDecision({'kind':x.get('kind')})", memory.snapshot(0)
    )
    assert result["decision"]["kind"] == "hold"


def test_no_depth_no_motion(memory):
    action = ActionValidator().validate({"kind": "search", "waypoint": [0, 10, 10]}, memory.snapshot(0))
    assert action["kind"] == "hold" and not action["accepted"]


def test_stale_sensor_capture_rejects_motion(memory):
    action = ActionValidator().validate(
        {"kind": "search", "waypoint": [0, 10, 10]},
        memory.snapshot(6),
        depth=np.ones((120, 160)) * 50,
        intrinsics=np.array([[100, 0, 80], [0, 100, 60], [0, 0, 1.0]]),
    )
    assert not action["accepted"]
    assert action["reason"] == "ego/depth capture is stale"


def test_blocked_depth_rejected_and_step_bounded(memory):
    k = np.array([[100, 0, 80], [0, 100, 60], [0, 0, 1.0]])
    view = memory.snapshot(0)
    decision = {"kind": "search", "waypoint": [0, 20, 10]}
    validator = ActionValidator()
    assert not validator.validate(decision, view, depth=np.ones((120, 160)) * 2, intrinsics=k)["accepted"]
    action = validator.validate(decision, view, depth=np.ones((120, 160)) * 50, intrinsics=k)
    assert action["kind"] == "move"
    assert np.linalg.norm(np.array(action["waypoint"]) - [0, 0, 10]) <= 4.00001


def test_behind_camera_requires_rotation_before_move(memory):
    k = np.array([[100, 0, 80], [0, 100, 60], [0, 0, 1.0]])
    action = ActionValidator().validate(
        {"kind": "search", "waypoint": [0, -10, 10]},
        memory.snapshot(0),
        depth=np.ones((120, 160)) * 50,
        intrinsics=k,
    )
    assert action["kind"] == "rotate"
