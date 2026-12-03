"""Offline data checks plus integration checks when local TrashNet is prepared."""

import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest

from src.data import download
from src.data.download import EXPECTED_COUNTS, PROJECT_ROOT, inspect_dataset, safe_extract
from src.data.pipeline import build_dataset
from src.data.prepare import CLASS_MAPPING, MANIFEST_FIELDS, split_records


@pytest.fixture
def small_dataset(tmp_path):
    root = tmp_path / "images"
    for label_index, label in enumerate(CLASS_MAPPING):
        (root / label).mkdir(parents=True)
        for index in range(12):
            pixels = np.zeros((12, 16, 3), dtype=np.uint8)
            pixels[:, :, 0] = np.arange(16) * 16
            pixels[:, :, 1] = label_index * 35
            pixels[:, :, 2] = index * 20
            Image.fromarray(pixels).save(root / label / f"{index}.png")
    return root


def test_validation_reports_corruption_duplicates_and_count_discrepancies(small_dataset):
    original = small_dataset / "cardboard/0.png"
    (small_dataset / "glass/duplicate.png").write_bytes(original.read_bytes())
    (small_dataset / "metal/broken.jpg").write_bytes(b"invalid jpeg")
    report = inspect_dataset(small_dataset, {label: 12 for label in CLASS_MAPPING})
    assert report["total_images"] == 74
    assert report["valid_images"] == 73
    assert len(report["corrupted_images"]) == 1
    assert len(report["byte_duplicate_groups"]) == 1
    assert len(report["pixel_duplicate_groups"]) == 1
    assert report["conflicting_duplicate_labels"][0]["labels"] == ["cardboard", "glass"]
    assert report["discrepancies"]


@pytest.mark.parametrize("member", ["../outside.jpg", "/outside.jpg", "C:/outside.jpg", "dataset-resized/../../outside.jpg", "dataset-resized\\bad.jpg"])
def test_unsafe_archive_is_rejected_before_extraction(tmp_path, member):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("dataset-resized/glass/valid.jpg", b"placeholder")
        # ZipInfo's constructor normalizes Windows separators; preserve the raw
        # malicious filename so this checks the reader rather than the ZIP writer.
        info = zipfile.ZipInfo("placeholder")
        info.filename = member
        bundle.writestr(info, b"unsafe")
    raw = tmp_path / "raw"
    with pytest.raises(ValueError):
        safe_extract(archive, raw)
    assert not (raw / "dataset-resized").exists()


def test_download_is_idempotent_and_records_provenance(tmp_path, monkeypatch):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as bundle:
        image = io.BytesIO()
        Image.new("RGB", (4, 4), "red").save(image, format="PNG")
        bundle.writestr("dataset-resized/glass/image.png", image.getvalue())
    calls = []

    def open_source(*args, **kwargs):
        calls.append(args[0])
        return io.BytesIO(payload.getvalue())

    monkeypatch.setattr(download.urllib.request, "urlopen", open_source)
    monkeypatch.setattr(download, "EXPECTED_COUNTS", {"glass": 1})
    raw = tmp_path / "raw"
    first = download.acquire(raw)
    archive = raw / "dataset-resized.zip"
    image = raw / "dataset-resized/glass/image.png"
    timestamps = (archive.stat().st_mtime_ns, image.stat().st_mtime_ns)
    assert download.acquire(raw) == first
    assert len(calls) == 1
    assert timestamps == (archive.stat().st_mtime_ns, image.stat().st_mtime_ns)
    source = json.loads((raw / "source.json").read_text())
    assert source["sha256"] == download.sha256_file(archive)
    image.write_bytes(b"modified")
    with pytest.raises(ValueError, match="differs from archive"):
        download.acquire(raw)


def assert_split_integrity(splits, original):
    assert sum(map(len, splits.values())) == len(original)
    assert {row["path"] for rows in splits.values() for row in rows} == {row["path"] for row in original}
    seen_paths, seen_bytes, seen_pixels = set(), set(), set()
    for rows in splits.values():
        paths = {r["path"] for r in rows}
        hashes = {r["sha256"] for r in rows}
        pixels = {r["pixel_sha256"] for r in rows}
        assert not seen_paths & paths
        assert not seen_bytes & hashes
        assert not seen_pixels & pixels
        seen_paths.update(paths)
        seen_bytes.update(hashes)
        seen_pixels.update(pixels)
        assert {row["class_name"] for row in rows} == set(CLASS_MAPPING)
        assert all(int(row["class_index"]) == CLASS_MAPPING[row["class_name"]] for row in rows)


def test_splits_are_reproducible_and_keep_conflicting_duplicates_together(small_dataset):
    duplicate = small_dataset / "glass/duplicate.png"
    duplicate.write_bytes((small_dataset / "cardboard/0.png").read_bytes())
    report = inspect_dataset(small_dataset, {label: 12 for label in CLASS_MAPPING})
    rows = report["images"]
    splits = split_records(rows)
    assert splits == split_records(list(reversed(rows)))
    assert splits != split_records(rows, seed=43)
    assert_split_integrity(splits, rows)
    assert CLASS_MAPPING == dict(zip(sorted(EXPECTED_COUNTS), range(6)))


@pytest.fixture
def prepared_small_dataset(small_dataset, tmp_path):
    report = inspect_dataset(small_dataset, {label: 12 for label in CLASS_MAPPING})
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "class_mapping.json").write_text(json.dumps(CLASS_MAPPING))
    for name, rows in split_records(report["images"]).items():
        with (processed / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, MANIFEST_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return processed, small_dataset


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_pipeline_shapes_ranges_and_evaluation_determinism(prepared_small_dataset, split):
    processed, root = prepared_small_dataset
    dataset = build_dataset(split, processed, root, batch_size=5)
    first_pass = list(dataset.as_numpy_iterator())
    with (processed / f"{split}.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    assert sum(len(labels) for _, labels in first_pass) == len(expected)
    assert {int(label) for _, labels in first_pass for label in labels} == set(range(6))
    for images, labels in first_pass:
        assert images.shape == (len(labels), 224, 224, 3)
        assert 0 < len(labels) <= 5
        assert images.dtype == np.float32
        assert labels.dtype == np.int32
        assert np.isfinite(images).all()
        assert images.min() >= 0 and images.max() <= 255
    if split != "train":
        second_pass = list(dataset.as_numpy_iterator())
        no_augmentation = list(build_dataset(split, processed, root, batch_size=5, augment=False).as_numpy_iterator())
        for (images, labels), (again, again_labels), (plain, _) in zip(first_pass, second_pass, no_augmentation):
            np.testing.assert_array_equal(images, again)
            np.testing.assert_array_equal(labels, again_labels)
            np.testing.assert_array_equal(images, plain)
        assert np.concatenate([labels for _, labels in first_pass]).tolist() == [int(row["class_index"]) for row in expected]


def test_training_augmentation_is_active_and_seeded(prepared_small_dataset):
    processed, root = prepared_small_dataset
    first = next(iter(build_dataset("train", processed, root, batch_size=5)))
    again = next(iter(build_dataset("train", processed, root, batch_size=5)))
    plain = next(iter(build_dataset("train", processed, root, batch_size=5, augment=False)))
    np.testing.assert_array_equal(first[1], again[1])
    np.testing.assert_allclose(first[0], again[0])
    np.testing.assert_array_equal(first[1], plain[1])
    assert not np.array_equal(first[0].numpy(), plain[0].numpy())


def test_inconsistent_class_mapping_is_rejected(prepared_small_dataset):
    processed, root = prepared_small_dataset
    (processed / "class_mapping.json").write_text(json.dumps({"glass": 0}))
    with pytest.raises(ValueError, match="Class mapping"):
        build_dataset("train", processed, root)


def test_local_trashnet_manifests_match_recorded_audit():
    raw = PROJECT_ROOT / "data/raw/dataset-resized"
    processed = PROJECT_ROOT / "data/processed"
    if not raw.exists() or not (processed / "test.csv").exists() or not (processed / "validation_report.json").exists():
        pytest.skip("Run download and prepare to enable the local TrashNet integration check")
    # Keep the complete automated suite away from real held-out image bytes.
    # Fresh byte validation belongs to the explicitly executed evaluator.
    report = json.loads((processed / "validation_report.json").read_text(encoding="utf-8"))
    assert report["class_counts"] == EXPECTED_COUNTS
    assert report["total_images"] == report["valid_images"] == 2527
    assert not report["discrepancies"]
    splits = {}
    for name in ("train", "validation", "test"):
        with (processed / f"{name}.csv").open() as stream:
            splits[name] = list(csv.DictReader(stream))
    assert_split_integrity(splits, report["images"])
    regenerated = split_records(report["images"])
    for name, rows in regenerated.items():
        assert splits[name] == [{key: str(row[key]) for key in MANIFEST_FIELDS} for row in rows]
        for label, count in EXPECTED_COUNTS.items():
            observed = sum(row["class_name"] == label for row in rows)
            ratio = 0.70 if name == "train" else 0.15
            assert abs(observed - count * ratio) <= 4
