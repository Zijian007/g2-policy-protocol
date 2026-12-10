import numpy as np
import pytest

from g2_policy_protocol.processing.dataset_sources import image_size, resolve_sources
from g2_policy_protocol.processing.mixture import MixtureIndex, repeat_plan
from g2_policy_protocol.runtime.images import resize_rgb


def test_single_path_and_multi_source_resolution(tmp_path):
    rel = resolve_sources({"root": "./data", "path": "owner/task"}, base_dir=tmp_path)
    assert rel[0]["path"] == str(tmp_path / "data/owner/task")
    assert rel[0]["repo_id"].startswith("local/")

    abs_dir = tmp_path / "exports/umi_right"
    absolute = resolve_sources({"root": "./ignored", "path": str(abs_dir)}, base_dir=tmp_path)
    assert absolute[0]["path"] == str(abs_dir)
    assert absolute[0]["repo_id"] == resolve_sources({"path": str(abs_dir)}, base_dir=tmp_path)[0]["repo_id"]

    sources = resolve_sources({"sources": [{"path": "a"}, {"path": str(tmp_path / "b")}]}, base_dir=tmp_path)
    assert [s["path"] for s in sources] == [str(tmp_path / "data/a"), str(tmp_path / "b")]

    shorthand = resolve_sources({"sources": ["a", str(tmp_path / "b")]}, base_dir=tmp_path)
    assert shorthand == sources


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"repo_id": "owner/task"},
        {"path": "a", "sources": [{"path": "b"}]},
        {"path": ""},
        {"path": "hf://org/task"},
        {"sources": []},
        {"sources": [""]},
        {"sources": [{"path": "a", "weight": 1}, {"path": "b"}]},
        {"sources": [{"path": "a", "weight": 1}, "b"]},
        {"sources": [{"path": "a", "weight": float("nan")}]},
        {"sources": [{"path": "a", "weight": True}]},
        {"sources": [{"path": "a", "weight": "automatic"}]},
        {"sources": [{"path": "a", "weight": "auto"}, {"path": "b", "weight": 1}]},
        {"sources": [{"path": "a", "weight": "auto"}, {"path": "b"}]},
        {"sources": [{"path": "a"}, {"path": "a"}]},
        {"sources": ["a", "a"]},
        {"sources": [{"path": "a", "repo_id": "b"}]},
        {"sources": [{"path": "a"}], "image_size": [0, 224]},
    ],
)
def test_invalid_sources(data, tmp_path):
    with pytest.raises(ValueError):
        resolve_sources(data, base_dir=tmp_path)


def test_proportional_and_weighted_episode_mixtures():
    assert repeat_plan([[3, 3], [3, 3]]) == [[1, 1], [1, 1]]
    index = MixtureIndex([[3, 3], [3, 3]], [3, 1], seed=7)
    assert index.proportions == [0.75, 0.25]
    assert len(index) == 24
    assert [index.locate(i)[0] for i in range(len(index))].count(0) == 18
    assert index.locate(23) == (1, 5, 7)
    assert index.rows == MixtureIndex([[3, 3], [3, 3]], [3, 1], seed=7).rows
    assert repeat_plan([[2] * 10, [3] * 10], [2.2, 1], 5) == repeat_plan([[2] * 10, [3] * 10], [2.2, 1], 5)
    with pytest.raises(IndexError):
        index.locate(24)


def test_auto_weight_uses_natural_sample_proportions(tmp_path):
    sources = resolve_sources(
        {"sources": [{"path": "a", "weight": "auto"}, {"path": "b", "weight": "auto"}]},
        base_dir=tmp_path,
    )
    assert [source["weight"] for source in sources] == [None, None]
    index = MixtureIndex([[3, 3], [9, 9]], [source["weight"] for source in sources])
    assert len(index) == 24
    assert index.proportions == [0.25, 0.75]
    assert [index.locate(i)[0] for i in range(len(index))].count(0) == 6
    assert index.rows == MixtureIndex([[3, 3], [9, 9]]).rows


def test_resize_preserves_aspect_ratio_and_dtype():
    image = np.full((4, 8, 3), 255, np.uint8)
    result = resize_rgb(image, (8, 8))
    assert result.shape == (8, 8, 3)
    assert not result[:2].any()
    assert result[2:6].min() == 255
    floating = resize_rgb(image.astype(np.float32) / 255, (8, 8))
    np.testing.assert_array_equal(floating, result / 255)
    assert image_size({"image_size": [8, 8]}) == (8, 8)


def test_resize_mode_stretches_without_padding():
    image = np.full((10, 20, 3), 200, np.uint8)
    stretched = resize_rgb(image, (8, 8), "resize")
    assert stretched.shape == (8, 8, 3) and stretched.min() == 200
    assert resize_rgb(image, (8, 8)).min() == 0  # letterbox pads with black


def test_source_digest_tracks_nested_shared_code(tmp_path, monkeypatch):
    from g2_policy_protocol.processing import fingerprints

    protocol_root = tmp_path / "g2_policy_protocol"
    contract_source = protocol_root / "contracts" / "policy.py"
    encoding_source = protocol_root / "processing" / "encoding.py"
    for source in (contract_source, encoding_source):
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("original")
    monkeypatch.setattr(fingerprints, "__file__", str(protocol_root / "processing" / "fingerprints.py"))
    original_digest = fingerprints.source_digest()
    assert fingerprints.source_digest() == original_digest
    contract_source.write_text("changed policy semantics")
    contract_digest = fingerprints.source_digest()
    assert contract_digest != original_digest
    encoding_source.write_text("changed action encoding")
    assert fingerprints.source_digest() != contract_digest


def test_dataset_identity_ignores_mtime_and_mount_path_but_tracks_content(tmp_path):
    import os
    import shutil

    from g2_policy_protocol.processing.fingerprints import dataset_identity

    first = tmp_path / "disk_a" / "ds"
    (first / "meta").mkdir(parents=True)
    (first / "data").mkdir(parents=True)
    (first / "videos").mkdir(parents=True)
    (first / "meta" / "info.json").write_text('{"codebase_version": "v2.1"}')
    payload = first / "data" / "episode_000000.parquet"
    payload.write_bytes(b"0123456789")
    (first / "videos" / "cam.mp4").write_bytes(b"video-bytes")

    baseline = dataset_identity(first)

    # Touching mtime must not invalidate the identity.
    os.utime(payload, (1_700_000_000, 1_700_000_000))
    assert dataset_identity(first) == baseline

    # Moving/copying to another mount path must keep the same identity.
    second = tmp_path / "disk_b" / "relocated"
    shutil.copytree(first, second)
    os.utime(second / "meta" / "info.json", (1_700_000_123, 1_700_000_123))
    assert dataset_identity(second) == baseline

    # Changing metadata content or payload file size must change the identity.
    (second / "meta" / "info.json").write_text('{"codebase_version": "v2.1", "note": "updated"}')
    assert dataset_identity(second) != baseline

    payload.write_bytes(b"0123456789-extra")
    assert dataset_identity(first) != baseline
