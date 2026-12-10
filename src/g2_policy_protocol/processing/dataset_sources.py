"""Resolve dataset paths and weights from training configuration."""

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict


class DatasetSource(TypedDict):
    name: str
    path: str
    repo_id: str
    weight: float | None


def image_size(dataset_settings: Mapping[str, Any]) -> tuple[int, int] | None:
    value = dataset_settings.get("image_size")
    if value is not None and (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(dimension) is not int or dimension <= 0 for dimension in value)
    ):
        raise ValueError("data.image_size must be [height, width] with positive integers")
    return None if value is None else tuple(value)


def _resolve_local_path(value: Any, *, root: Path, field_name: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "://" in value:
        raise ValueError(f"{field_name} must be a nonempty local path")
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _synthetic_repo_id(path: Path) -> str:
    return "local/" + hashlib.sha256(str(path).encode()).hexdigest()[:16]


def resolve_sources(dataset_settings: Mapping[str, Any], *, base_dir: str | Path) -> list[DatasetSource]:
    """Resolve paths against an explicit repository root, without accessing disk."""
    if not isinstance(dataset_settings, dict) or dataset_settings.keys() - {
        "root",
        "path",
        "sources",
        "cameras",
        "image_size",
    }:
        raise ValueError("G2 data fields must be root, path, sources, cameras and image_size")
    image_size(dataset_settings)
    if ("path" in dataset_settings) == ("sources" in dataset_settings):
        raise ValueError("Set exactly one of data.path and data.sources")
    root = dataset_settings.get("root", "./data")
    if not isinstance(root, str) or not root.strip() or "://" in root:
        raise ValueError("data.root must be a nonempty local path")
    root = Path(root).expanduser()
    root = (Path(base_dir) / root).resolve() if not root.is_absolute() else root.resolve()
    if "path" in dataset_settings:
        value = dataset_settings["path"]
        resolved = _resolve_local_path(value, root=root, field_name="data.path")
        return [{"name": value, "path": str(resolved), "repo_id": _synthetic_repo_id(resolved), "weight": None}]
    entries = dataset_settings["sources"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("data.sources must be a nonempty list")
    result = []
    for entry in entries:
        if isinstance(entry, str):
            entry = {"path": entry}
        if not isinstance(entry, dict) or entry.keys() - {"name", "path", "weight"}:
            raise ValueError("Each data.sources entry accepts a path string or mapping with name, path and weight")
        value = entry.get("path")
        resolved = _resolve_local_path(value, root=root, field_name="Each data.sources.path")
        name = entry.get("name", value)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each source name must be a nonempty string")
        weight = entry.get("weight")
        if (
            weight != "auto"
            and "weight" in entry
            and (type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0)
        ):
            raise ValueError(f"Source {name}: weight must be 'auto' or a finite positive number")
        result.append(
            {
                "name": name,
                "path": str(resolved),
                "repo_id": _synthetic_repo_id(resolved),
                "weight": weight,
            }
        )
    if len({source["name"] for source in result}) != len(result):
        raise ValueError("Source names must be unique")
    if any(source["weight"] == "auto" for source in result):
        if not all(source["weight"] == "auto" for source in result):
            raise ValueError(
                "Set weight: auto on all sources, omit it on all sources, or use numeric weights on all sources"
            )
        for source in result:
            source["weight"] = None
    if any(source["weight"] is None for source in result) and not all(source["weight"] is None for source in result):
        raise ValueError("Set weight on all sources or omit it on all sources")
    return result
