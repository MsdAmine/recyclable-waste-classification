"""Acquire and audit the upstream TrashNet resized archive without deleting data."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.request
import zipfile

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
EXPECTED_COUNTS = {
    "cardboard": 403, "glass": 501, "metal": 410,
    "paper": 594, "plastic": 482, "trash": 137,
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def safe_extract(archive, raw_dir):
    """Validate all ZIP paths before extraction; never overwrite differing files."""
    raw_dir = Path(raw_dir).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        members = []
        seen = set()
        total_size = 0
        for info in bundle.infolist():
            # Windows ZipInfo normalizes backslashes in filename; inspect the
            # original archive spelling before accepting a destination.
            name = info.orig_filename
            path = PurePosixPath(name)
            mode = info.external_attr >> 16
            if (path.is_absolute() or ".." in path.parts or "\\" in name
                    or ":" in name or stat.S_ISLNK(mode)):
                raise ValueError(f"Unsafe ZIP member: {name}")
            if any(part.endswith((".", " ")) for part in path.parts):
                raise ValueError(f"Unsafe Windows ZIP member: {name}")
            # macOS resource forks and Finder files are not dataset images.
            if "__MACOSX" in path.parts or path.name == ".DS_Store":
                continue
            if not path.parts or path.parts[0] != "dataset-resized":
                raise ValueError(f"Unexpected archive root: {name}")
            target = raw_dir.joinpath(*path.parts)
            if not target.resolve().is_relative_to(raw_dir):
                raise ValueError(f"ZIP member escapes destination: {name}")
            if info.is_dir():
                continue
            key = name.casefold()
            if key in seen:
                raise ValueError(f"Repeated ZIP destination: {name}")
            seen.add(key)
            total_size += info.file_size
            if info.file_size > 20 * 1024**2 or total_size > 1024**3:
                raise ValueError("Archive exceeds extraction size limits")
            members.append((info, path))

        # Stage a complete CRC-checked extraction before exposing a new dataset.
        with tempfile.TemporaryDirectory(prefix="trashnet-", dir=raw_dir) as staging:
            stage = Path(staging)
            for info, path in members:
                target = stage.joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            destination = raw_dir / "dataset-resized"
            if destination.exists():
                for _, path in members:
                    existing = raw_dir.joinpath(*path.parts)
                    if not existing.is_file() or sha256_file(existing) != sha256_file(stage.joinpath(*path.parts)):
                        raise ValueError(f"Existing extraction differs from archive: {existing}")
            else:
                (stage / "dataset-resized").rename(destination)
    return raw_dir / "dataset-resized"


def inspect_dataset(dataset_dir, expected_counts=None):
    """Verify/decode every image and report byte and decoded-pixel duplicates."""
    dataset_dir = Path(dataset_dir)
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    records, corrupted, unexpected = [], [], []
    counts = Counter()
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(dataset_dir)
        if path.name == ".DS_Store":
            continue
        if len(relative.parts) != 2 or relative.parts[0] not in expected_counts or path.suffix.lower() not in IMAGE_SUFFIXES:
            unexpected.append(relative.as_posix())
            continue
        label = relative.parts[0]
        counts[label] += 1
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                mode, channels = image.mode, len(image.getbands())
                rgb = image.convert("RGB")
                pixel_hash = hashlib.sha256(f"{width}x{height}:RGB:".encode() + rgb.tobytes()).hexdigest()
            records.append({
                "path": relative.as_posix(), "class_name": label,
                "sha256": sha256_file(path), "pixel_sha256": pixel_hash,
                "width": width, "height": height, "mode": mode, "channels": channels,
            })
        except (OSError, ValueError, SyntaxError) as error:
            corrupted.append({"path": relative.as_posix(), "error": str(error)})

    def duplicates(key):
        groups = defaultdict(list)
        for record in records:
            groups[record[key]].append(record)
        return [
            {"hash": digest, "paths": [r["path"] for r in group],
             "labels": sorted({r["class_name"] for r in group})}
            for digest, group in sorted(groups.items()) if len(group) > 1
        ]

    discrepancies = [f"{name}: expected {expected}, found {counts[name]}"
                     for name, expected in expected_counts.items() if counts[name] != expected]
    if corrupted:
        discrepancies.append(f"{len(corrupted)} corrupted images")
    if unexpected:
        discrepancies.append(f"{len(unexpected)} unexpected files")
    pixel_duplicates = duplicates("pixel_sha256")
    conflicts = [group for group in pixel_duplicates if len(group["labels"]) > 1]
    return {
        "expected_counts": expected_counts, "class_counts": dict(sorted(counts.items())),
        "total_images": sum(counts.values()), "valid_images": len(records),
        "dimensions": dict(Counter(f"{r['width']}x{r['height']}" for r in records)),
        "color_modes": dict(Counter(r["mode"] for r in records)),
        "channel_counts": dict(Counter(str(r["channels"]) for r in records)),
        "corrupted_images": corrupted, "byte_duplicate_groups": duplicates("sha256"),
        "pixel_duplicate_groups": pixel_duplicates, "conflicting_duplicate_labels": conflicts,
        "unexpected_files": unexpected, "discrepancies": discrepancies, "images": records,
    }


def acquire(raw_dir=PROJECT_ROOT / "data/raw"):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "dataset-resized.zip"
    provenance_path = raw_dir / "source.json"
    if not archive.exists():
        temporary = archive.with_suffix(".zip.part")
        try:
            with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            with zipfile.ZipFile(temporary) as bundle:
                if bundle.testzip() is not None:
                    raise ValueError("Archive CRC validation failed")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    digest = sha256_file(archive)
    if provenance_path.exists():
        previous = json.loads(provenance_path.read_text(encoding="utf-8"))
        if previous["sha256"] != digest:
            raise ValueError("Archive checksum differs from the recorded download")
    write_json(provenance_path, {"source_url": SOURCE_URL, "sha256": digest, "archive_bytes": archive.stat().st_size})
    dataset_dir = safe_extract(archive, raw_dir)
    report = inspect_dataset(dataset_dir)
    write_json(raw_dir / "validation_report.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "images"}, indent=2))
    print(f"Archive SHA-256: {digest}")
    if report["conflicting_duplicate_labels"]:
        print("WARNING: conflicting duplicate labels found; retain and group these images when splitting.")
    if report["discrepancies"]:
        raise ValueError("Dataset validation failed; inspect data/raw/validation_report.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    acquire(parser.parse_args().raw_dir)


if __name__ == "__main__":
    main()
