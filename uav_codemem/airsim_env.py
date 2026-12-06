"""AirSim capture and explicitly enabled simulator motion. Never uses privileged target state."""

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .airsim_rpc import AirSimRPC, xyz, xyzw
from .geometry import ENU_FROM_NED, camera_intrinsics, camera_transform_from_airsim, quaternion_rotation

logger = logging.getLogger(__name__)


class AirSimEnv:
    def __init__(self, host="127.0.0.1", port=41451, vehicle="Drone1", camera="0", allow_motion=False):
        self.rpc = AirSimRPC(host, port, timeout=90.0)
        if not self.rpc.call("ping"):
            raise RuntimeError("AirSim ping failed")
        self.vehicle, self.camera, self.allow_motion = vehicle, camera, allow_motion
        self.start_timestamp = None
        collision = self.rpc.call("simGetCollisionInfo", vehicle)
        # AirSim retains its last collision, including contact during initial spawning.
        self.initial_collision_timestamp = int(collision.get("time_stamp", 0))

    def now(self):
        """Current simulated sensor-clock time, including perception/generation latency."""
        state = self.rpc.call("getMultirotorState", self.vehicle)
        if self.start_timestamp is None:
            self.start_timestamp = int(state["timestamp"])
        return max(0.0, (int(state["timestamp"]) - self.start_timestamp) / 1e9)

    def capture(self, out_dir, index, frame_prefix="frame"):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        state = self.rpc.call("getMultirotorState", self.vehicle)
        info = self.rpc.call("simGetCameraInfo", self.camera, self.vehicle, False)
        requests = [
            {
                "camera_name": self.camera,
                "image_type": image_type,
                "pixels_as_float": image_type == 1,
                "compress": False,
            }
            for image_type in [0, 1]
        ]
        images = self.rpc.call("simGetImages", requests, self.vehicle, False)
        if len(images) != 2 or not images[0]["width"] or not images[1]["width"]:
            raise RuntimeError("AirSim returned an empty scene/depth image")
        rgb_response, depth_response = images
        height, width = rgb_response["height"], rgb_response["width"]
        raw = rgb_response["image_data_uint8"]
        raw = bytes(raw) if isinstance(raw, list) else raw
        channels = len(raw) // (height * width)
        if channels not in (3, 4):
            raise RuntimeError("Unexpected AirSim scene channels")
        # AirSim uncompressed scene buffers are RGB (older project wrappers may convert to BGR).
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, channels)[:, :, :3]
        depth = np.asarray(depth_response["image_data_float"], dtype=np.float32).reshape(
            depth_response["height"], depth_response["width"]
        )
        if depth.shape != rgb.shape[:2]:
            raise RuntimeError("Scene and depth resolutions differ; explicit registration is required")
        timestamp_ns = int(rgb_response.get("time_stamp") or state["timestamp"])
        if self.start_timestamp is None:
            self.start_timestamp = timestamp_ns
        timestamp = max(0.0, (timestamp_ns - self.start_timestamp) / 1e9)
        camera_position = xyz(rgb_response.get("camera_position") or info["pose"]["position"])
        camera_orientation = xyzw(rgb_response.get("camera_orientation") or info["pose"]["orientation"])
        kinematics = state["kinematics_estimated"]
        frame_id = f"{frame_prefix}_{index:05d}"
        image_path, depth_path = out_dir / f"{frame_id}.png", out_dir / f"{frame_id}.depth.npy"
        Image.fromarray(rgb).save(image_path)
        np.save(depth_path, depth, allow_pickle=False)
        collision = self.rpc.call("simGetCollisionInfo", self.vehicle)
        frame = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "rgb": str(image_path.resolve()),
            "depth": str(depth_path.resolve()),
            "depth_kind": "z",
            "pose_source": "airsim_simulated_sensor",
            "intrinsics": camera_intrinsics(width, height, info["fov"]).tolist(),
            "world_from_camera": camera_transform_from_airsim(camera_position, camera_orientation).tolist(),
            "position": (ENU_FROM_NED @ xyz(kinematics["position"])).tolist(),
            "body_rotation": (ENU_FROM_NED @ quaternion_rotation(xyzw(kinematics["orientation"]))).tolist(),
            "velocity": (ENU_FROM_NED @ xyz(kinematics["linear_velocity"])).tolist(),
            "collision": bool(collision["has_collided"])
            and int(collision.get("time_stamp", 0)) > self.initial_collision_timestamp,
            "collision_raw": bool(collision["has_collided"]),
            "collision_timestamp_ns": int(collision.get("time_stamp", 0)),
            "detections": [],
        }
        (out_dir / f"{frame_id}.json").write_text(json.dumps(frame, indent=2))
        return frame

    def takeoff(self, altitude_m=10.0, mode="velocity"):
        if not self.allow_motion:
            raise PermissionError("Simulator motion requires --allow-motion")
        if not 2 <= float(altitude_m) <= 30 or mode not in {"velocity", "altitude", "builtin"}:
            raise ValueError("Simulator takeoff requires 2..30 m altitude and a supported mode")
        self.rpc.call("enableApiControl", True, self.vehicle)
        if not self.rpc.call("armDisarm", True, self.vehicle):
            raise RuntimeError("Simulator arming reported failure")
        if mode == "velocity":
            # Duration-based RPCs avoid moveOnPath's exact endpoint termination.
            # Every vertical pulse is <=1 s and <=2 m/s, with new sensor feedback.
            deadline = time.monotonic() + 80
            pulses = 0
            while True:
                state = self.rpc.call("getMultirotorState", self.vehicle)
                altitude = -xyz(state["kinematics_estimated"]["position"])[2]
                error = float(altitude_m) - altitude
                if abs(error) <= 0.35:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Bounded ascent deadline exceeded at altitude={altitude}")
                vz = -math.copysign(min(2.0, max(0.4, abs(error))), error)
                if not self.rpc.call(
                    "moveByVelocity",
                    0.0,
                    0.0,
                    vz,
                    1.0,
                    0,
                    {"is_rate": True, "yaw_or_rate": 0.0},
                    self.vehicle,
                ):
                    raise RuntimeError("Simulator vertical velocity pulse failed")
                pulses += 1
            success = self.rpc.call(
                "moveByVelocityZ",
                0.0,
                0.0,
                -float(altitude_m),
                2.0,
                0,
                {"is_rate": True, "yaw_or_rate": 0.0},
                self.vehicle,
            )
            state = self.rpc.call("getMultirotorState", self.vehicle)
            altitude = -xyz(state["kinematics_estimated"]["position"])[2]
            if not success or abs(altitude - float(altitude_m)) > 0.5:
                raise RuntimeError(f"Simulator ascent/hold failed at altitude={altitude}")
            return {
                "mode": mode,
                "altitude_rpc_success": bool(success),
                "requested_altitude_m": altitude_m,
                "actual_altitude_m": altitude,
                "vertical_pulses": pulses,
            }
        # Offscreen physics can advance more slowly than wall time. Keep a
        # generous bounded completion deadline and still check RPC/state.
        if mode == "builtin" and not self.rpc.call("takeoff", 60.0, self.vehicle):
            raise RuntimeError("Simulator built-in takeoff reported failure")
        success = self.rpc.call(
            "moveToZ",
            -float(altitude_m),
            2.0,
            60.0,
            {"is_rate": False, "yaw_or_rate": 0.0},
            -1.0,
            1.0,
            self.vehicle,
        )
        state = self.rpc.call("getMultirotorState", self.vehicle)
        altitude = -xyz(state["kinematics_estimated"]["position"])[2]
        if not success or abs(altitude - float(altitude_m)) > 2.0:
            raise RuntimeError(
                f"Simulator altitude command failed: requested={altitude_m}, actual={altitude}"
            )
        return {
            "mode": mode,
            "altitude_rpc_success": bool(success),
            "requested_altitude_m": altitude_m,
            "actual_altitude_m": altitude,
        }

    def execute(self, action):
        if not self.allow_motion:
            raise PermissionError("Simulator motion requires --allow-motion")
        if not action.get("accepted"):
            return
        success = True
        if action["kind"] == "move":
            north, east, down = ENU_FROM_NED.T @ np.asarray(action["waypoint"])
            state = self.rpc.call("getMultirotorState", self.vehicle)
            current = np.asarray(xyz(state["kinematics_estimated"]["position"]))
            delta = np.array([north, east]) - current[:2]
            distance = float(np.linalg.norm(delta))
            speed = min(float(action["speed_m_s"]), 2.0)
            velocity = delta / max(distance, 1e-6) * speed
            duration = min(distance / max(speed, 0.1), 2.0)
            success = self.rpc.call(
                "moveByVelocityZ",
                float(velocity[0]),
                float(velocity[1]),
                float(down),
                duration,
                0,
                {"is_rate": True, "yaw_or_rate": 0.0},
                self.vehicle,
            )
            # Stop horizontal velocity before waiting on the next model response.
            if success:
                success = self.rpc.call(
                    "moveByVelocityZ",
                    0.0,
                    0.0,
                    float(down),
                    1.0,
                    0,
                    {"is_rate": True, "yaw_or_rate": 0.0},
                    self.vehicle,
                )
        elif action["kind"] == "rotate":
            success = self.rpc.call("rotateToYaw", float(action["yaw_ned_deg"]), 10.0, 5.0, self.vehicle)
        collision = self.rpc.call("simGetCollisionInfo", self.vehicle)
        state = self.rpc.call("getMultirotorState", self.vehicle)
        return {
            "rpc_success": bool(success),
            "motion_command": action["kind"] in {"move", "rotate"},
            "control_mode": "bounded_velocity_z" if action["kind"] == "move" else action["kind"],
            "position_after_enu": (ENU_FROM_NED @ xyz(state["kinematics_estimated"]["position"])).tolist(),
            "collision": bool(collision["has_collided"])
            and int(collision.get("time_stamp", 0)) > self.initial_collision_timestamp,
            "collision_timestamp_ns": int(collision.get("time_stamp", 0)),
        }

    def close(self):
        cleanup = {"motion_enabled": self.allow_motion}
        if self.allow_motion:
            try:
                landed = bool(self.rpc.call("land", 60.0, self.vehicle))
                cleanup["landed"] = landed
                if landed:
                    self.rpc.call("armDisarm", False, self.vehicle)
                    self.rpc.call("enableApiControl", False, self.vehicle)
                else:
                    self.rpc.call("hover", self.vehicle)
                    cleanup["api_control_retained"] = True
                    logger.warning("Simulator landing failed; retaining API control and requesting hover")
            except (RuntimeError, OSError) as exc:
                logger.warning("Simulator cleanup failed: %s", exc)
                cleanup["error"] = str(exc)
        self.rpc.close()
        return cleanup
