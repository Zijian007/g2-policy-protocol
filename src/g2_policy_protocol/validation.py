"""Native numeric and message-field checks."""

import math
from collections.abc import Mapping

import numpy as np


def _reject_python_non_numeric(value, name):
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_python_non_numeric(item, name)
        return
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{name} must contain numeric values, got dtype {value.dtype}")
        return
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must contain numeric values, got {type(value).__name__}")


def _as_numeric_float32(value, name):
    if isinstance(value, np.ndarray):
        raw = value
        if raw.dtype == np.bool_ or raw.dtype.kind in ("U", "S"):
            raise ValueError(f"{name} must contain numeric values, got dtype {raw.dtype}")
        if raw.dtype == object:
            for item in raw.flat:
                if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
                    raise ValueError(f"{name} must contain numeric values, got {type(item).__name__}")
        elif raw.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{name} must contain numeric values, got dtype {raw.dtype}")
        return np.asarray(raw, dtype=np.float32)
    _reject_python_non_numeric(value, name)
    return np.asarray(value, dtype=np.float32)


def finite_vector(value, dim, name):
    if value is None:
        raise ValueError(f"{name} is required")
    arr = _as_numeric_float32(value, name)
    if arr.shape != (dim,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite ({dim},), got {arr.shape}")
    return np.ascontiguousarray(arr)


def finite_action_rows(value, dim, name="actions"):
    if value is None:
        raise ValueError(f"{name} are required")
    arr = _as_numeric_float32(value, name)
    if arr.ndim != 2 or not len(arr) or arr.shape[1] != dim or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite nonempty (T, {dim}), got {arr.shape}")
    return np.ascontiguousarray(arr)


def integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def number(value, name, minimum=None, exclusive_minimum=None):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
        or (minimum is not None and value < minimum)
        or (exclusive_minimum is not None and value <= exclusive_minimum)
    ):
        raise ValueError(f"{name} must be a finite number within its bounds")
    return float(value)


def text(value, name, min_length):
    if not isinstance(value, str) or len(value) < min_length:
        raise ValueError(f"{name} must be text of length >= {min_length}")


def boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")


def one_of(value, allowed, name):
    if value not in allowed:
        raise ValueError(f"{name} has an unsupported value")


def object_fields(value, name, fields=None, required=()):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    if fields is not None:
        missing = set(required) - value.keys()
        unknown = value.keys() - fields
        if missing or unknown:
            raise ValueError(f"{name}: missing={sorted(missing)}, unknown={sorted(unknown)}")


def array(value, name, minimum=None, maximum=None, unique=False):
    if (
        not isinstance(value, (list, tuple))
        or (minimum is not None and len(value) < minimum)
        or (maximum is not None and len(value) > maximum)
    ):
        raise ValueError(f"{name} must be an array within its length bounds")
    if unique:
        try:
            repeated = len(set(value)) != len(value)
        except TypeError as exc:
            raise ValueError(f"{name} must contain unique scalar values") from exc
        if repeated:
            raise ValueError(f"{name} must contain unique values")
