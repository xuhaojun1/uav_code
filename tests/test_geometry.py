import numpy as np
import pytest

from uav_codemem.geometry import (
    backproject,
    bbox_world_point,
    camera_transform_from_airsim,
    egocentric,
    transform,
)


def test_ned_to_enu_and_camera_axes():
    t = camera_transform_from_airsim([10, 20, -5], [0, 0, 0, 1])
    assert np.allclose(t[:3, 3], [20, 10, 5])
    assert np.allclose(t[:3, :3] @ [0, 0, 1], [0, 1, 0])  # camera forward is north
    assert np.allclose(t[:3, :3] @ [1, 0, 0], [1, 0, 0])  # camera right is east
    assert np.allclose(t[:3, :3] @ [0, 1, 0], [0, 0, -1])


def test_ray_depth_is_not_z_depth():
    k = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    assert np.allclose(backproject(1, 0, 10, k, "z"), [10, 0, 10])
    assert np.isclose(np.linalg.norm(backproject(1, 0, 10, k, "ray")), 10)
    with pytest.raises(ValueError):
        backproject(0, 0, 1, k, "uint8")


def test_uint8_depth_rejected():
    with pytest.raises(ValueError, match="uint8"):
        bbox_world_point([0, 0, 3, 3], np.ones((4, 4), dtype=np.uint8), np.eye(3), np.eye(4))


def test_invalid_rotation_rejected():
    t = np.eye(4)
    t[0, 0] = 2
    with pytest.raises(ValueError, match="orthonormal"):
        transform(t)


def test_camera_relative_direction_changes_with_pose():
    t = camera_transform_from_airsim([0, 0, 0], [0, 0, 0, 1])
    assert egocentric([10, 10, 0], t)["bearing_deg"] == pytest.approx(45)
