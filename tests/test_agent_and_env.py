import requests

from uav_codemem.agent import CodeAgent
from uav_codemem.airsim_env import AirSimEnv
from uav_codemem.memory import Memory
from uav_codemem.store import EventStore


class Response:
    def __init__(self, code):
        self.code = code

    def raise_for_status(self):
        pass

    def json(self):
        return {"text": self.code}


def test_model_error_repairs_with_explicit_feedback(tmp_path, monkeypatch):
    responses = iter([Response("ReturnDecision({})"), Response("ReturnDecision({'kind':'hold'})")])
    monkeypatch.setattr("uav_codemem.agent.requests.post", lambda *args, **kwargs: next(responses))
    store = EventStore(tmp_path / "events.db")
    view = Memory(store, "episode").snapshot(0)
    result = CodeAgent("http://localhost").decide(view, "Wait", "ReturnDecision({'kind':'stop'})")
    assert result["source"] == "llm"
    assert len(result["attempts"]) == 2
    assert "ProgramError" in result["attempts"][0]["error"]
    assert store.version == 0
    store.close()


def test_model_connection_failure_is_explicit_fallback(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("uav_codemem.agent.requests.post", unavailable)
    store = EventStore(tmp_path / "events.db")
    result = CodeAgent("http://localhost").decide(
        Memory(store, "episode").snapshot(0), "Wait", "ReturnDecision({'kind':'hold'})"
    )
    assert result["source"] == "template_fallback"
    assert "model_request" in result["attempts"][0]["error"]
    store.close()


class RPC:
    def __init__(self, landed=True):
        self.calls, self.landed = [], landed

    def call(self, method, *args):
        self.calls.append((method, args))
        if method == "land":
            return self.landed
        if method == "simGetCollisionInfo":
            return {"has_collided": False, "time_stamp": 0}
        if method == "getMultirotorState":
            return {"kinematics_estimated": {"position": {"x_val": 0, "y_val": 0, "z_val": -10}}}
        return True

    def close(self):
        self.calls.append(("close", ()))


def fake_env(landed=True):
    env = object.__new__(AirSimEnv)
    env.rpc, env.vehicle, env.allow_motion = RPC(landed), "Drone1", True
    env.initial_collision_timestamp = 0
    return env


def test_cleanup_lands_before_releasing_control():
    env = fake_env()
    assert env.close()["landed"]
    assert [method for method, _ in env.rpc.calls] == ["land", "armDisarm", "enableApiControl", "close"]


def test_failed_landing_retains_hover_control():
    env = fake_env(landed=False)
    assert env.close()["api_control_retained"]
    assert [method for method, _ in env.rpc.calls] == ["land", "hover", "close"]


def test_simulator_motion_uses_ned_and_rpc_success():
    env = fake_env()
    result = env.execute({"kind": "move", "waypoint": [2, 3, 10], "speed_m_s": 2, "accepted": True})
    assert env.rpc.calls[1][0] == "moveByVelocityZ"
    vx, vy, z = env.rpc.calls[1][1][:3]
    assert abs(vx / vy - 3 / 2) < 1e-6
    assert z == -10.0
    assert result["rpc_success"] and result["motion_command"]


def test_bounded_altitude_initialization_is_explicit():
    env = fake_env()
    initialization = env.takeoff(10)
    assert initialization["mode"] == "velocity"
    assert initialization["actual_altitude_m"] == 10
    assert [method for method, _ in env.rpc.calls] == [
        "enableApiControl",
        "armDisarm",
        "getMultirotorState",
        "moveByVelocityZ",
        "getMultirotorState",
    ]
