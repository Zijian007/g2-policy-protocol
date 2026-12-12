import numpy as np
import pytest

from g2_policy_protocol.contracts.policy import resolve_policy
from g2_policy_protocol.processing.encoding import encode_state, state_width
from g2_policy_protocol.processing.statistics import RunningStatistics


def test_flat_history_width_includes_every_enabled_modality_and_frame():
    # position(3) + rotation(6) + gripper(1) + joint(7) = 17 per arm (no duplicate gripper).
    policy = resolve_policy({"state": {"joint": {"enabled": True}}, "timing": {"history_steps": 2}}, horizon=4)
    assert state_width(policy, "both") == 68
    assert state_width(policy, "right") == 34


def test_shared_statistics_keep_history_columns_separate_and_include_chunk_tails():
    states = np.array([[1.0, 10.0], [3.0, 10.0]], np.float32)
    actions = np.array([[[0.0], [1.0], [2.0]], [[1.0], [2.0], [2.0]]], np.float32)
    state_stats, action_stats = RunningStatistics(), RunningStatistics()
    state_stats.update(states)
    action_stats.update(actions)
    np.testing.assert_array_equal(state_stats.get_statistics()["mean"], [2, 10])
    np.testing.assert_allclose(action_stats.get_statistics()["mean"], [8 / 6])


@pytest.mark.parametrize("kind,width", [("pose", 20), ("joint", 16)])
def test_state_history_does_not_require_an_unused_current_vector(kind, width):
    policy = resolve_policy(
        {
            "state": {"pose": {"enabled": kind == "pose"}, "joint": {"enabled": kind == "joint"}},
            "timing": {"history_steps": 2},
        },
        horizon=4,
    )
    history = np.arange(2 * width, dtype=np.float32).reshape(2, width)
    encoded = encode_state(policy, {f"observation/{kind}_history": history}, flatten=False)
    np.testing.assert_array_equal(encoded, history)


def test_delta_state_still_requires_its_declared_measured_reference():
    policy = resolve_policy(
        {
            "state": {
                "pose": {"enabled": False},
                "joint": {
                    "enabled": True,
                    "delta": True,
                    "method": "component",
                    "reference": {"source": "state", "scope": "chunk"},
                },
            },
            "timing": {"history_steps": 2},
        },
        horizon=4,
    )
    with pytest.raises(ValueError, match="Reference state requires observation/joint"):
        encode_state(policy, {"observation/joint_history": np.zeros((2, 16), np.float32)})


def test_pose_subcomponents_gripper_only_and_vision_only():
    pose = np.arange(20, dtype=np.float32)
    joint = np.arange(100, 116, dtype=np.float32)
    obs = {"observation/pose": pose, "observation/joint": joint}

    # Vision-only: pose, joint, and gripper all disabled -> 0-D state.
    vision_only = resolve_policy(
        {
            "state": {
                "pose": {"enabled": False},
                "joint": {"enabled": False},
                "gripper": {"enabled": False},
            },
            "timing": {"history_steps": 2},
        },
        horizon=4,
    )
    assert state_width(vision_only, "right") == 0
    assert state_width(vision_only, "both") == 0
    assert encode_state(vision_only, {}, "right", flatten=True).shape == (0,)
    assert encode_state(vision_only, {}, "right", flatten=False).shape == (2, 0)

    # Gripper-only (auto picks pose gripper because action.pose is enabled).
    gripper_only = resolve_policy(
        {
            "state": {
                "pose": {"enabled": False},
                "joint": {"enabled": False},
                "gripper": {"enabled": True},
            }
        },
        horizon=4,
    )
    assert state_width(gripper_only, "right") == 1
    assert state_width(gripper_only, "both") == 2
    np.testing.assert_array_equal(encode_state(gripper_only, obs, "right"), np.array([19.0], np.float32))
    np.testing.assert_array_equal(encode_state(gripper_only, obs, "both"), np.array([9.0, 19.0], np.float32))

    # Gripper-only with joint action automatically reads gripper from joint modality.
    gripper_joint = resolve_policy(
        {
            "state": {
                "pose": {"enabled": False},
                "joint": {"enabled": False},
                "gripper": {"enabled": True},
            },
            "action": {
                "pose": {"enabled": False},
                "joint": {"enabled": True},
            },
        },
        horizon=4,
    )
    np.testing.assert_array_equal(encode_state(gripper_joint, obs, "right"), np.array([115.0], np.float32))

    # Pose position + gripper (no rotation): 3 + 1 = 4 dims per arm.
    pos_grip = resolve_policy(
        {
            "state": {
                "pose": {"enabled": True, "components": {"position": True, "rotation": False}},
                "joint": {"enabled": False},
                "gripper": {"enabled": True},
            }
        },
        horizon=4,
    )
    assert state_width(pos_grip, "right") == 4
    assert state_width(pos_grip, "both") == 8
    np.testing.assert_array_equal(
        encode_state(pos_grip, obs, "right"), np.array([10.0, 11.0, 12.0, 19.0], np.float32)
    )
    np.testing.assert_array_equal(
        encode_state(pos_grip, obs, "both"),
        np.array([0.0, 1.0, 2.0, 9.0, 10.0, 11.0, 12.0, 19.0], np.float32),
    )

    # Pose rotation only (no position, no gripper): 6 dims per arm.
    rot_only = resolve_policy(
        {
            "state": {
                "pose": {"enabled": True, "components": {"position": False, "rotation": True}},
                "joint": {"enabled": False},
                "gripper": {"enabled": False},
            }
        },
        horizon=4,
    )
    assert state_width(rot_only, "right") == 6
    np.testing.assert_array_equal(encode_state(rot_only, obs, "right"), pose[13:19])

    # Joint without gripper: 7 dims per arm.
    joint_only = resolve_policy(
        {
            "state": {
                "pose": {"enabled": False},
                "joint": {"enabled": True},
                "gripper": {"enabled": False},
            }
        },
        horizon=4,
    )
    assert state_width(joint_only, "right") == 7
    np.testing.assert_array_equal(encode_state(joint_only, obs, "right"), joint[8:15])

    # Enabled pose with both position and rotation disabled is rejected.
    with pytest.raises(ValueError, match="requires position or rotation to be true"):
        resolve_policy(
            {"state": {"pose": {"enabled": True, "components": {"position": False, "rotation": False}}}},
            horizon=4,
        )


def test_legacy_state_normalization_and_image_history_validation():
    legacy = resolve_policy(
        {
            "state": {
                "pose": {
                    "enabled": True,
                    "delta": True,
                    "method": "se3",
                    "reference": {"source": "state", "scope": "chunk"},
                },
                "joint": {"enabled": False},
            },
            "timing": {"history_steps": 2},
        },
        horizon=4,
    )
    assert legacy["state"]["pose"]["enabled"] is True
    assert legacy["state"]["pose"]["components"] == {"position": True, "rotation": True}
    assert legacy["state"]["pose"]["delta"] == {
        "enabled": True,
        "mode": "se3",
        "reference": "state",
        "scope": "chunk",
    }
    assert legacy["state"]["gripper"]["enabled"] is True
    assert legacy["state"]["joint"]["enabled"] is False
    assert legacy["timing"]["image_history"] == "latest"

    contact = resolve_policy({"timing": {"image_history": "contact_sheet"}}, horizon=4)
    assert contact["timing"]["image_history"] == "contact_sheet"

    with pytest.raises(ValueError, match="policy.timing.image_history"):
        resolve_policy({"timing": {"image_history": "grid"}}, horizon=4)
