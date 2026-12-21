"""Configuration choices have independently checked numerical meanings."""

import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g2_policy_protocol.capabilities import policy_capabilities
from g2_policy_protocol.contracts.policy import resolve_policy
from g2_policy_protocol.processing.encoding import ActionCodec, encode_state
from g2_policy_protocol.processing.geometry import matrix_to_pose


def transform(position, angles):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
    result[:3, 3] = position
    return result


def pair(matrix, gripper):
    return np.tile(matrix_to_pose(matrix, gripper, "rot6d"), 2)


# scope only matters for delta methods.
METHOD_SCOPES = [(None, None), ("component", "chunk"), ("component", "step"), ("se3", "chunk"), ("se3", "step")]


@pytest.mark.parametrize("method,scope", METHOD_SCOPES)
@pytest.mark.parametrize("rotation", ["rot6d", "quaternion", "axis_angle"])
@pytest.mark.parametrize("arm", ["both", "left", "right"])
def test_pose_method_and_scope_match_geometry_and_restore_wire_targets(method, scope, rotation, arm):
    spec: dict = {"coordinates": {"rotation": rotation}}
    if method is not None:
        spec["delta"] = {"enabled": True, "mode": method, "reference": "state", "scope": scope}
    else:
        spec["delta"] = {"enabled": False}
    policy = resolve_policy({"action": {"pose": spec}}, horizon=3)
    start = transform([0.4, -0.3, 0.6], [0.2, -0.1, np.pi / 2])
    matrices = [
        transform([0.5, -0.25, 0.62], [0.3, -0.2, 1.3]),
        transform([0.55, -0.23, 0.65], [0.35, -0.15, 1.2]),
        transform([0.6, -0.2, 0.7], [0.4, -0.1, 1.1]),
    ]
    targets = np.stack([pair(matrix, grip) for matrix, grip in zip(matrices, [0.1, 0.7, 0.4], strict=True)])
    observation = {"observation/pose": pair(start, 0.6)}
    codec = ActionCodec(policy, arm)
    encoded = codec.encode(targets, observation)
    expected = []
    reference = start
    for matrix, grip in zip(matrices, [0.1, 0.7, 0.4], strict=True):
        local = np.linalg.inv(reference) @ matrix if method == "se3" else matrix
        value = matrix_to_pose(local, grip, rotation)
        if method == "component":
            value[:-1] -= matrix_to_pose(reference, 0, rotation)[:-1]
        expected.append(np.tile(value, 2 if arm == "both" else 1))
        if scope == "step":
            reference = matrix
    np.testing.assert_allclose(encoded, expected, atol=5e-7)
    decoded = codec.decode(encoded, observation)
    active = slice(None) if arm == "both" else slice(0, 10) if arm == "left" else slice(10, 20)
    np.testing.assert_allclose(decoded[:, active], targets[:, active], atol=1e-6)
    if arm != "both":
        inactive = slice(10, 20) if arm == "left" else slice(0, 10)
        np.testing.assert_array_equal(decoded[:, inactive], np.tile(observation["observation/pose"][inactive], (3, 1)))
    assert resolve_policy(policy, horizon=3) == policy


@pytest.mark.parametrize("method", ["component", "se3"])
@pytest.mark.parametrize("rotation", ["rot6d", "quaternion", "axis_angle"])
def test_state_history_uses_the_configured_method_and_chunk_reference(method, rotation):
    matrices = [transform([0.3, 0.2, 0.5], [0.1, 0.2, 0.3]), transform([0.4, 0.3, 0.6], [0.2, 0.3, 0.5])]
    history = np.stack([pair(matrix, 0.7) for matrix in matrices])
    policy = resolve_policy(
        {
            "state": {
                "pose": {
                    "coordinates": {"rotation": rotation},
                    "delta": {"enabled": True, "mode": method, "reference": "state", "scope": "chunk"},
                }
            },
            "timing": {"history_steps": 2},
        },
        horizon=3,
    )
    observation = {"observation/pose": history[-1], "observation/pose_history": history}
    actual = encode_state(policy, observation, "right", flatten=False)
    expected = []
    for matrix in matrices:
        local = np.linalg.inv(matrices[-1]) @ matrix if method == "se3" else matrix
        value = matrix_to_pose(local, 0.7, rotation)
        if method == "component":
            value[:-1] -= matrix_to_pose(matrices[-1], 0, rotation)[:-1]
        expected.append(value)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("rotation", ["rot6d", "quaternion", "axis_angle"])
@pytest.mark.parametrize("arm", ["both", "left", "right"])
@pytest.mark.parametrize("horizon", [1, 50])
def test_se3_chunk_keeps_distinct_arm_references_and_absolute_grippers(rotation, arm, horizon):
    rng = np.random.default_rng(42)
    positions = rng.normal(size=(horizon + 1, 2, 3))
    rotations = Rotation.random((horizon + 1) * 2, random_state=rng).as_matrix().reshape(-1, 2, 3, 3)
    matrices = np.broadcast_to(np.eye(4), (horizon + 1, 2, 4, 4)).copy()
    matrices[..., :3, :3] = rotations
    matrices[..., :3, 3] = positions
    grippers = rng.uniform(size=(horizon + 1, 2))
    wire = matrix_to_pose(matrices, grippers).reshape(horizon + 1, 20)
    policy = resolve_policy(
        {
            "action": {
                "pose": {
                    "coordinates": {"rotation": rotation},
                    "delta": {"enabled": True, "mode": "se3", "reference": "state", "scope": "chunk"},
                }
            }
        },
        horizon=horizon,
    )
    observation = {"observation/pose": wire[0]}
    codec = ActionCodec(policy, arm)
    actual = codec.encode(wire[1:], observation)

    # Independent rigid-body equations catch timestep/arm broadcasting mistakes.
    relative = np.broadcast_to(np.eye(4), (horizon, 2, 4, 4)).copy()
    reference_rotation = rotations[0].swapaxes(-1, -2)
    relative[..., :3, :3] = reference_rotation @ rotations[1:]
    relative[..., :3, 3] = (reference_rotation @ (positions[1:] - positions[0])[..., None])[..., 0]
    selection = slice(None) if arm == "both" else slice(0, 1) if arm == "left" else slice(1, 2)
    expected = matrix_to_pose(relative[:, selection], grippers[1:, selection], rotation).reshape(horizon, -1)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    restored = codec.decode(actual, observation).reshape(horizon, 2, 10)
    np.testing.assert_allclose(restored[:, selection], wire[1:].reshape(horizon, 2, 10)[:, selection], atol=2e-6)
    np.testing.assert_array_equal(
        actual.reshape(horizon, 2 if arm == "both" else 1, -1)[..., -1], grippers[1:, selection].astype(np.float32)
    )


@pytest.mark.parametrize(
    "spec,message",
    [
        ({"delta": "true"}, "delta must be a YAML mapping"),
        ({"delta": 1}, "delta must be a YAML mapping"),
        ({"delta": True}, "delta must be a YAML mapping"),
        ({"method": "se3"}, "Unknown YAML field"),
        ({"reference": {"source": "state", "scope": "chunk"}}, "Unknown YAML field"),
        ({"delta": {"enabled": "true"}}, "delta.enabled must be a YAML boolean"),
        ({"delta": {"enabled": 1}}, "delta.enabled must be a YAML boolean"),
        ({"delta": {"enabled": True}}, "delta.mode must be"),
        ({"coordinates": {"parent_frame": "reference"}}, "parent_frame must be one of"),
        ({"delta": {"enabled": False, "reference": "state", "scope": "chunk"}}, "reference/scope requires"),
        ({"delta": {"enabled": True, "mode": "se3", "reference": "object", "scope": "chunk"}}, "must be one of"),
        (
            {"delta": {"enabled": True, "mode": "component", "reference": "state", "scope": "sequence"}},
            "delta.scope",
        ),
        ({"quantity": "twist"}, "quantity must be one of"),
        ({"spatial": {"mode": "relative"}}, "Unknown YAML field"),
        ({"temporal": {"anchor": "object"}}, "Unknown YAML field"),
    ],
)
def test_invalid_combinations_fail_at_config_boundary(spec, message):
    with pytest.raises(ValueError, match=message):
        resolve_policy({"action": {"pose": spec}}, horizon=3)


def test_state_relative_to_itself_requires_history():
    with pytest.raises(ValueError, match="history_steps > 1"):
        resolve_policy(
            {
                "state": {
                    "pose": {
                        "delta": {"enabled": True, "mode": "component", "reference": "state", "scope": "chunk"},
                    }
                }
            },
            horizon=3,
        )


def test_parent_frame_rejects_unsupported_links():
    with pytest.raises(ValueError, match="parent_frame must be one of"):
        resolve_policy({"action": {"pose": {"coordinates": {"parent_frame": "camera"}}}}, horizon=3)


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_model_horizon_is_validated_at_the_shared_boundary(horizon):
    with pytest.raises(ValueError, match="policy.timing.action_horizon"):
        resolve_policy({}, horizon=horizon)


@pytest.mark.parametrize(
    "key,value",
    [
        ("history_steps", 0),
        ("stride_steps", True),
        ("target_offset_steps", -1),
        ("sample_hz", float("nan")),
        ("sample_hz", float("inf")),
        ("sample_hz", 0),
    ],
)
def test_invalid_timing_is_rejected_without_a_framework_validator(key, value):
    with pytest.raises(ValueError, match=f"policy.timing.{key}"):
        resolve_policy({"timing": {key: value}}, horizon=3)


@pytest.mark.parametrize(
    "source,context",
    [
        ("state", None),
        ("action", "command_pose"),
    ],
)
def test_se3_action_advertises_only_the_needed_command_context(source, context):
    policy = resolve_policy(
        {
            "action": {
                "pose": {
                    "delta": {"enabled": True, "mode": "se3", "reference": source, "scope": "chunk"},
                }
            }
        },
        horizon=3,
    )
    caps = policy_capabilities(policy, [], prompt=False, reset=True)
    assert set(caps["observation_spec"]["context_keys"]) == ({context} if context else set())


@pytest.mark.parametrize("source", ["action", "state"])
def test_policy_capabilities_exposes_action_source(source):
    policy = resolve_policy({"action": {"pose": {"source": source}}}, horizon=3)
    caps = policy_capabilities(policy, [], prompt=False, reset=True)
    assert caps["action_spec"]["source"] == source


def test_relative_labels_do_not_mutate_config_or_observations():
    raw = {
        "action": {"pose": {"delta": {"enabled": True, "mode": "component", "reference": "action", "scope": "step"}}}
    }
    original = copy.deepcopy(raw)
    policy = resolve_policy(raw, horizon=3)
    observation = {"observation/pose": pair(np.eye(4), 0.6), "observation/command_pose": pair(np.eye(4), 0.0)}
    targets = np.stack([pair(np.eye(4), 0.2)] * 3)
    original_targets = targets.copy()
    ActionCodec(policy).encode(targets, observation)
    assert raw == original
    np.testing.assert_array_equal(targets, original_targets)


def test_joint_se3_is_rejected():
    with pytest.raises(ValueError, match="must be component"):
        resolve_policy(
            {
                "action": {
                    "pose": {"enabled": False},
                    "joint": {
                        "enabled": True,
                        "delta": {"enabled": True, "mode": "se3", "reference": "state", "scope": "chunk"},
                    },
                }
            },
            horizon=3,
        )


def test_codec_rejects_removed_twist_in_saved_numerical_contract():
    policy = resolve_policy({}, horizon=3)
    policy["action"]["pose"]["quantity"] = "twist"
    with pytest.raises(ValueError, match="Unsupported G2 control quantity"):
        ActionCodec(policy).encode(np.zeros((3, 14)), {})


@pytest.mark.parametrize("arm", ["both", "left", "right"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_action_boundaries_reject_nonfinite_wire_and_padded_model_values(arm, invalid):
    codec = ActionCodec(resolve_policy({}, horizon=3), arm)
    wire = np.zeros((3, 20), np.float32)
    wire[0, -1] = invalid
    with pytest.raises(ValueError, match="finite"):
        codec.encode(wire, {})
    model = np.zeros((3, 32), np.float32)
    model[0, -1] = invalid
    with pytest.raises(ValueError, match="finite"):
        codec.decode(model, {})


@pytest.mark.parametrize("kind,width", [("pose", 20), ("joint", 16)])
def test_state_boundary_rejects_nonfinite_history_before_conversion(kind, width):
    policy = resolve_policy(
        {
            "state": {
                "pose": {"enabled": kind == "pose"},
                "joint": {"enabled": kind == "joint"},
            }
        },
        horizon=3,
    )
    values = np.zeros(width, np.float32)
    values[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        encode_state(policy, {f"observation/{kind}": values}, "left")


@pytest.mark.parametrize("quantity", ["velocity", "torque"])
def test_removed_joint_quantities_are_rejected(quantity):
    with pytest.raises(ValueError, match="policy.action.joint.quantity"):
        resolve_policy(
            {
                "action": {
                    "pose": {"enabled": False},
                    "joint": {"enabled": True, "quantity": quantity},
                }
            },
            horizon=3,
        )
