"""Resolve and validate the ``policy`` section of a training config.

This module owns policy defaults, semantic queries, merge semantics, validation and calibration constraints.
"""

import copy
import math
from collections.abc import Mapping
from typing import Any, Literal, TypedDict

from ..constraints import validate_rigid_transform

ArmSelection = Literal["left", "right", "both"]


class PolicyTiming(TypedDict):
    sample_hz: float
    history_steps: int
    image_history: Literal["latest", "contact_sheet"]
    action_horizon: int
    target_offset_steps: int
    stride_steps: int


class DeltaSpec(TypedDict):
    enabled: bool
    mode: Literal["component", "se3"] | None
    reference: Literal["state", "action"] | None
    scope: Literal["chunk", "step"] | None


class PoseComponents(TypedDict):
    position: bool
    rotation: bool


class Coordinates(TypedDict):
    parent_frame: Literal["base_link", "arm_base_link"]
    ee_frame: str
    rotation: Literal["rot6d", "quaternion", "axis_angle"]
    flange_to_tcp: dict[str, list[list[float]]] | None


class _BranchFields(TypedDict):
    enabled: bool
    delta: DeltaSpec


class GripperStateBranch(TypedDict):
    enabled: bool


class PolicyBranch(_BranchFields, total=False):
    """Pose branches have coordinates (and components on state.pose); action branches have quantity and source."""

    coordinates: Coordinates
    components: PoseComponents
    quantity: Literal["pose", "position"]
    source: Literal["state", "action"]


class PolicySemantics(TypedDict):
    state: dict[str, Any]
    action: dict[str, PolicyBranch]
    timing: PolicyTiming


# --- Read-only policy queries --------------------------------------------------

SOURCES = ("state", "action")
METHODS = ("component", "se3")
DELTA_MODES = METHODS
KINDS = ("pose", "joint")
STATE_BRANCHES = ("pose", "joint", "gripper")
IMAGE_HISTORY_MODES = ("latest", "contact_sheet")
# Branch kind -> config quantity -> wire control_quantity.
QUANTITIES = {
    "joint": {"position": "joint_position"},
    "pose": {"pose": "pose_target"},
}
COORDINATES = {
    "parent_frame": "base_link",
    "ee_frame": "flange",
    "rotation": "rot6d",
    "flange_to_tcp": None,
}
POSE_COMPONENTS = {
    "position": True,
    "rotation": True,
}
DELTA_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "mode": None,
    "reference": None,
    "scope": None,
}


def active_action(policy: PolicySemantics) -> tuple[str, PolicyBranch]:
    """Return the single action branch of a resolved, validated policy."""
    kind = next(kind for kind, branch in policy["action"].items() if branch["enabled"])
    return kind, policy["action"][kind]


def control_quantity(policy: PolicySemantics) -> str:
    kind, branch = active_action(policy)
    return QUANTITIES[kind][branch["quantity"]]


def action_source(policy: PolicySemantics) -> str:
    _, branch = active_action(policy)
    return branch["source"]


def _branch_uses_legacy_delta(branch: Any) -> bool:
    if not isinstance(branch, Mapping):
        return False
    return (
        ("delta" in branch and not isinstance(branch["delta"], Mapping))
        or "method" in branch
        or "reference" in branch
    )


def is_legacy_state(state: Any) -> bool:
    """True when a state mapping uses an older schema (missing gripper, flat pose flags, or legacy delta)."""
    if not isinstance(state, Mapping):
        return False
    if "gripper" not in state and ("pose" in state or "joint" in state):
        return True
    pose = state.get("pose")
    if isinstance(pose, Mapping):
        if "components" not in pose or "position" in pose or "rotation" in pose:
            return True
        if _branch_uses_legacy_delta(pose):
            return True
    if _branch_uses_legacy_delta(state.get("joint")):
        return True
    return False


def is_legacy_policy(policy: Any) -> bool:
    """True when a policy mapping uses any legacy state or action branch layout."""
    if not isinstance(policy, Mapping):
        return False
    if is_legacy_state(policy.get("state")):
        return True
    action = policy.get("action")
    if isinstance(action, Mapping):
        if any(_branch_uses_legacy_delta(action.get(kind)) for kind in KINDS):
            return True
    return False


def _canonical_policy(policy: Mapping[str, Any]) -> Mapping[str, Any]:
    if is_legacy_policy(policy):
        return normalize_legacy_policy(policy)
    return policy


def _state_mapping(policy: Mapping[str, Any]) -> Mapping[str, Any]:
    return _canonical_policy(policy)["state"]


def active_state_branches(policy: PolicySemantics) -> tuple[str, ...]:
    """Return enabled state branches in canonical order (empty tuple for vision-only)."""
    state = _state_mapping(policy)
    return tuple(name for name in STATE_BRANCHES if state[name]["enabled"])


def gripper_source(policy: PolicySemantics) -> Literal["pose", "joint"]:
    """Infer which wire modality supplies the state gripper reading (pose -> joint -> active action)."""
    state = _state_mapping(policy)
    if state["pose"]["enabled"]:
        return "pose"
    if state["joint"]["enabled"]:
        return "joint"
    action_kind, _ = active_action(policy)
    return "pose" if action_kind == "pose" else "joint"


def state_uses_kind(policy: PolicySemantics, kind: str) -> bool:
    """True when pose/joint wire values are needed by any enabled state branch."""
    state = _state_mapping(policy)
    if kind == "pose":
        return state["pose"]["enabled"] or (state["gripper"]["enabled"] and gripper_source(policy) == "pose")
    if kind == "joint":
        return state["joint"]["enabled"] or (state["gripper"]["enabled"] and gripper_source(policy) == "joint")
    return False


def uses_kind(policy: PolicySemantics, kind: str) -> bool:
    """True when pose/joint values are needed as state or action."""
    return state_uses_kind(policy, kind) or policy["action"][kind]["enabled"]


def command_reference_kinds(policy: PolicySemantics) -> tuple[str, ...]:
    """Kinds with an enabled branch relative to the recorded command (needs command_<kind>)."""
    canonical = _canonical_policy(policy)
    state = canonical["state"]
    action = canonical["action"]
    return tuple(
        kind
        for kind in KINDS
        if any(_relative_to_command(branch) for branch in (state[kind], action[kind]))
    )


def uses_arm_base(policy: PolicySemantics) -> bool:
    """True when an enabled pose branch is expressed in arm_base_link (needs base_to_parent)."""
    state = _state_mapping(policy)
    return any(
        branch["enabled"] and branch["coordinates"]["parent_frame"] == "arm_base_link"
        for branch in (state["pose"], policy["action"]["pose"])
    )


def _relative_to_command(branch):
    delta = branch["delta"]
    return branch["enabled"] and delta["enabled"] and delta["reference"] == "action"


def _normalize_legacy_branch(branch: dict[str, Any], path: str) -> dict[str, Any]:
    """Convert legacy ``delta: bool / method / reference: {source, scope}`` into ``delta: {enabled, mode, reference, scope}``."""
    out = copy.deepcopy(branch)
    has_legacy_delta = (
        ("delta" in out and not isinstance(out["delta"], dict))
        or "method" in out
        or "reference" in out
    )
    if not has_legacy_delta:
        return out
    if "delta" in out and isinstance(out["delta"], dict):
        raise ValueError(f"{path}: cannot mix nested delta block with legacy method/reference fields")
    delta_raw = out.pop("delta", False)
    if type(delta_raw) is not bool:
        raise ValueError(f"{path}.delta must be a YAML boolean or mapping")
    method_val = out.pop("method", None)
    ref_raw = out.pop("reference", None)
    if ref_raw is not None:
        if not isinstance(ref_raw, dict) or set(ref_raw) - {"source", "scope"}:
            raise ValueError(f"{path}.reference fields must be ['scope', 'source']")
        ref_source = ref_raw.get("source")
        ref_scope = ref_raw.get("scope")
    else:
        ref_source = None
        ref_scope = None
    out["delta"] = {
        "enabled": delta_raw,
        "mode": method_val,
        "reference": ref_source,
        "scope": ref_scope,
    }
    return out


def normalize_legacy_policy(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize older policy dicts (legacy flat delta, flat pose flags, or missing gripper) in memory."""
    result = copy.deepcopy(dict(raw))
    state = result.get("state")
    if isinstance(state, dict):
        pose = state.get("pose")
        if isinstance(pose, dict):
            pose = _normalize_legacy_branch(pose, "policy.state.pose")
            if "position" in pose or "rotation" in pose:
                if "components" in pose:
                    raise ValueError("policy.state.pose: cannot mix components block with legacy position/rotation")
                comps: dict[str, Any] = {}
                if "position" in pose:
                    comps["position"] = pose.pop("position")
                if "rotation" in pose:
                    comps["rotation"] = pose.pop("rotation")
                pose["components"] = comps
            elif "components" not in pose:
                pose["components"] = copy.deepcopy(POSE_COMPONENTS)
            state["pose"] = pose
        joint = state.get("joint")
        if isinstance(joint, dict):
            state["joint"] = _normalize_legacy_branch(joint, "policy.state.joint")
        if "gripper" not in state and ("pose" in state or "joint" in state):
            pose_enabled = state["pose"].get("enabled", True) if isinstance(state.get("pose"), dict) else True
            joint_enabled = state["joint"].get("enabled", False) if isinstance(state.get("joint"), dict) else False
            if type(pose_enabled) is bool and type(joint_enabled) is bool:
                state["gripper"] = {"enabled": pose_enabled or joint_enabled}
    action = result.get("action")
    if isinstance(action, dict):
        for kind in KINDS:
            if isinstance(action.get(kind), dict):
                action[kind] = _normalize_legacy_branch(action[kind], f"policy.action.{kind}")
    return result


# --- Resolution and validation ------------------------------------------------


def default_policy_dict(*, horizon: int = 50, sample_hz: float = 30.0) -> PolicySemantics:
    """Return a canonical default policy mapping with ``state: {pose, joint, gripper}`` and nested ``delta``."""
    return {
        "state": {
            "pose": _state_branch_defaults("pose", enabled=True),
            "joint": _state_branch_defaults("joint", enabled=False),
            "gripper": _state_branch_defaults("gripper", enabled=True),
        },
        "action": {
            "pose": _action_branch_defaults("pose", enabled=True),
            "joint": _action_branch_defaults("joint", enabled=False),
        },
        "timing": {
            "sample_hz": sample_hz,
            "history_steps": 1,
            "image_history": "latest",
            "action_horizon": horizon,
            "target_offset_steps": 0,
            "stride_steps": 1,
        },
    }


def resolve_policy(raw: Mapping[str, Any], *, horizon: int, sample_hz: float = 30.0) -> PolicySemantics:
    """Fill defaults into a partial policy and validate it once, at the configuration boundary.

    The model owns its prediction horizon; a copied ``timing.action_horizon`` must match it.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("policy must be a YAML mapping")
    raw_timing = raw.get("timing", {})
    if isinstance(raw_timing, Mapping) and "action_horizon" in raw_timing:
        declared = raw_timing["action_horizon"]
        if type(declared) is not int or declared != horizon:
            raise ValueError(
                "policy.timing.action_horizon must match the model prediction horizon; adapters cannot override it"
            )
    normalized = normalize_legacy_policy(raw) if is_legacy_policy(raw) else dict(raw)
    policy = default_policy_dict(horizon=horizon, sample_hz=sample_hz)
    merge(policy, normalized, "policy")
    validate_policy(policy)
    return policy


def merge(base, override, path=""):
    """Merge explicit branch switches and partial leaves."""
    if not isinstance(override, dict):
        raise ValueError(f"{path or 'settings'} must be a YAML mapping")
    if path == "policy" and is_legacy_policy(override):
        override = normalize_legacy_policy(override)
    for key, value in override.items():
        name = f"{path}.{key}" if path else key
        if key not in base:
            raise ValueError(f"Unknown YAML field: {name}")
        if isinstance(base[key], dict):
            merge(base[key], value, name)
        else:
            base[key] = copy.deepcopy(value)
    # Turning delta.enabled off also clears mode/reference/scope unless explicitly given.
    if path in (
        "policy.state.pose.delta",
        "policy.state.joint.delta",
        "policy.action.pose.delta",
        "policy.action.joint.delta",
    ):
        if override.get("enabled") is False:
            for field_name in ("mode", "reference", "scope"):
                if field_name not in override:
                    base[field_name] = None


def validate_policy(policy: PolicySemantics) -> None:
    if not isinstance(policy, dict) or policy.keys() != {"state", "action", "timing"}:
        raise ValueError("policy fields must be state, action and timing")

    # Validate state (pose / joint / gripper; all may be disabled for vision-only).
    state = policy["state"]
    if not isinstance(state, dict) or state.keys() != set(STATE_BRANCHES):
        raise ValueError(f"policy.state fields must be {sorted(STATE_BRANCHES)}")
    for branch_name in STATE_BRANCHES:
        _validate_state_branch(state[branch_name], branch_name)

    # Validate action (joint / pose; exactly one enabled).
    action = policy["action"]
    if not isinstance(action, dict) or action.keys() != {"joint", "pose"}:
        raise ValueError("policy.action fields must be joint and pose")
    for kind, branch in action.items():
        _validate_action_branch(branch, kind)
    active_actions = [kind for kind, branch in action.items() if branch["enabled"]]
    if len(active_actions) != 1:
        raise ValueError("policy.action requires exactly one active branch")
    if action["pose"]["enabled"]:
        _validate_coordinates(action["pose"]["coordinates"], "policy.action.pose.coordinates")

    # Validate timing.
    timing = policy["timing"]
    expected_timing = {
        "sample_hz",
        "history_steps",
        "image_history",
        "action_horizon",
        "target_offset_steps",
        "stride_steps",
    }
    if not isinstance(timing, dict) or timing.keys() != expected_timing:
        raise ValueError(f"policy.timing fields must be {sorted(expected_timing)}")
    for key in ("history_steps", "action_horizon", "target_offset_steps", "stride_steps"):
        value = timing[key]
        if type(value) is not int or value < (0 if key == "target_offset_steps" else 1):
            raise ValueError(f"policy.timing.{key} must be a valid integer step count")
    hz = timing["sample_hz"]
    if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("policy.timing.sample_hz must be a positive finite number")
    _choice(timing["image_history"], IMAGE_HISTORY_MODES, "policy.timing.image_history")
    if timing["history_steps"] == 1:
        for branch_name in ("pose", "joint"):
            branch = state[branch_name]
            delta = branch["delta"]
            if branch["enabled"] and delta["enabled"] and delta["reference"] == "state":
                raise ValueError(f"policy.state.{branch_name} relative to reference: state requires history_steps > 1")

    kind, branch = active_action(policy)
    _choice(branch["quantity"], QUANTITIES[kind], f"policy.action.{kind}.quantity")


def _state_branch_defaults(branch_name: str, *, enabled: bool = False) -> dict[str, Any]:
    if branch_name == "gripper":
        return {"enabled": enabled}
    if branch_name == "pose":
        return {
            "enabled": enabled,
            "coordinates": copy.deepcopy(COORDINATES),
            "components": copy.deepcopy(POSE_COMPONENTS),
            "delta": copy.deepcopy(DELTA_DEFAULTS),
        }
    return {
        "enabled": enabled,
        "delta": copy.deepcopy(DELTA_DEFAULTS),
    }


def _action_branch_defaults(kind: str, *, enabled: bool = False) -> dict[str, Any]:
    if kind == "pose":
        return {
            "enabled": enabled,
            "quantity": "pose",
            "source": "action",
            "coordinates": copy.deepcopy(COORDINATES),
            "delta": copy.deepcopy(DELTA_DEFAULTS),
        }
    return {
        "enabled": enabled,
        "quantity": "position",
        "source": "action",
        "delta": copy.deepcopy(DELTA_DEFAULTS),
    }


def _choice(value, choices, path):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{path} must be one of {tuple(choices)}")


def _validate_state_branch(branch: Any, branch_name: str) -> None:
    path = f"policy.state.{branch_name}"
    expected = _state_branch_defaults(branch_name)
    if not isinstance(branch, dict) or branch.keys() != expected.keys():
        raise ValueError(f"{path} fields must be {sorted(expected)}")
    if type(branch["enabled"]) is not bool:
        raise ValueError(f"{path}.enabled must be a YAML boolean")
    if branch_name == "gripper":
        return
    if branch_name == "pose":
        components = branch["components"]
        if not isinstance(components, dict) or components.keys() != POSE_COMPONENTS.keys():
            raise ValueError(f"{path}.components fields must be {sorted(POSE_COMPONENTS)}")
        for subkey in ("position", "rotation"):
            if type(components[subkey]) is not bool:
                raise ValueError(f"{path}.components.{subkey} must be a YAML boolean")
        if branch["enabled"] and not (components["position"] or components["rotation"]):
            raise ValueError(
                f"{path}.components requires position or rotation to be true when enabled; "
                f"set {path}.enabled: false instead"
            )
        if not isinstance(branch["coordinates"], dict) or branch["coordinates"].keys() != COORDINATES.keys():
            raise ValueError(f"{path}.coordinates fields must be {sorted(COORDINATES)}")
        if branch["enabled"]:
            _validate_coordinates(branch["coordinates"], f"{path}.coordinates")
    _validate_branch_delta(branch, "state", branch_name)


def _validate_action_branch(branch: Any, kind: str) -> None:
    path = f"policy.action.{kind}"
    expected = _action_branch_defaults(kind)
    if not isinstance(branch, dict) or branch.keys() != expected.keys():
        raise ValueError(f"{path} fields must be {sorted(expected)}")
    if type(branch["enabled"]) is not bool:
        raise ValueError(f"{path}.enabled must be a YAML boolean")
    if kind == "pose" and (
        not isinstance(branch["coordinates"], dict) or branch["coordinates"].keys() != COORDINATES.keys()
    ):
        raise ValueError(f"{path}.coordinates fields must be {sorted(COORDINATES)}")
    _validate_branch_delta(branch, "action", kind)


def _validate_branch_delta(branch, group, kind):
    path = f"policy.{group}.{kind}"
    if group == "action":
        _choice(branch["source"], SOURCES, f"{path}.source")
    delta = branch["delta"]
    if not isinstance(delta, dict) or delta.keys() != DELTA_DEFAULTS.keys():
        raise ValueError(f"{path}.delta fields must be {sorted(DELTA_DEFAULTS)}")
    if type(delta["enabled"]) is not bool:
        raise ValueError(f"{path}.delta.enabled must be a YAML boolean")
    if not delta["enabled"]:
        if delta["mode"] is not None:
            raise ValueError(f"{path}.delta: mode requires delta.enabled: true")
        if delta["reference"] is not None or delta["scope"] is not None:
            raise ValueError(f"{path}.delta: reference/scope requires delta.enabled: true")
        return
    if kind == "joint":
        if delta["mode"] != "component":
            raise ValueError(f"{path}.delta.mode must be component for joint deltas")
    elif delta["mode"] not in DELTA_MODES:
        raise ValueError(f"{path}.delta.mode must be component or se3")
    _choice(delta["reference"], SOURCES, f"{path}.delta.reference")
    _choice(delta["scope"], ("chunk", "step"), f"{path}.delta.scope")


def _validate_coordinates(coordinates, path):
    _choice(coordinates["parent_frame"], ("base_link", "arm_base_link"), f"{path}.parent_frame")
    for key in ("ee_frame", "rotation"):
        if not isinstance(coordinates[key], str) or not coordinates[key].strip():
            raise ValueError(f"{path}.{key} must be a nonempty string")
    if coordinates["rotation"] not in ("rot6d", "quaternion", "axis_angle"):
        raise ValueError(f"{path}.rotation must be rot6d, quaternion or axis_angle")
    tcp = coordinates["flange_to_tcp"]
    if tcp is not None:
        if not isinstance(tcp, dict) or tcp.keys() != {"left", "right"}:
            raise ValueError(f"{path}.flange_to_tcp must contain left and right transforms")
        for side, transform in tcp.items():
            validate_rigid_transform(transform, f"{path}.flange_to_tcp.{side}")
    if (coordinates["ee_frame"] == "flange") != (tcp is None):
        raise ValueError(f"{path}: A named TCP requires flange_to_tcp; flange requires null flange_to_tcp")
