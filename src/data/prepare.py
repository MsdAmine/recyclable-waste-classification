"""Create reproducible, duplicate-aware TrashNet split manifests."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data.download import EXPECTED_COUNTS, PROJECT_ROOT, inspect_dataset, write_json


SEED = 42
CLASS_MAPPING = {name: index for index, name in enumerate(sorted(EXPECTED_COUNTS))}
MANIFEST_FIELDS = ["path", "class_name", "class_index", "sha256", "pixel_sha256"]


def split_records(records, seed=SEED):
    """Stratify pixel groups, preserving all files and their original labels.

    Mixed-label groups use the alphabetically first label only as a split stratum;
    labels in the output are never changed. Ratios are approximate at group level.
    """
    groups = defaultdict(list)
    for record in sorted(records, key=lambda row: row["path"]):
        groups[record["pixel_sha256"]].append(record)
    if len({record["path"] for record in records}) != len(records):
        raise ValueError("Repeated image path in input records")
    keys = sorted(groups)
    strata = {key: min(row["class_name"] for row in group) for key, group in groups.items()}
    labels = [strata[key] for key in keys]
    train, remainder = train_test_split(keys, test_size=0.30, random_state=seed, stratify=labels)
    validation, test = train_test_split(
        remainder, test_size=0.5, random_state=seed,
        stratify=[strata[key] for key in remainder],
    )
    splits = {}
    for name, group_keys in (("train", train), ("validation", validation), ("test", test)):
        splits[name] = sorted(
            [dict(record, class_index=CLASS_MAPPING[record["class_name"]])
             for key in group_keys for record in groups[key]], key=lambda row: row["path"],
        )
        if {row["class_name"] for row in splits[name]} != set(CLASS_MAPPING):
            raise ValueError(f"Not all six classes are represented in {name}")
    return splits


def prepare(dataset_dir=PROJECT_ROOT / "data/raw/dataset-resized", processed_dir=PROJECT_ROOT / "data/processed"):
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    report = inspect_dataset(dataset_dir)
    write_json(processed_dir / "validation_report.json", report)
    if report["discrepancies"]:
        raise ValueError("Dataset validation failed; inspect the saved validation report")
    splits = split_records(report["images"])
    write_json(processed_dir / "class_mapping.json", CLASS_MAPPING)
    for name, records in splits.items():
        with (processed_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    summary = {
        "seed": SEED, "target_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "grouping": "SHA-256 of decoded RGB pixels and original dimensions",
        "conflict_policy": "Retain original labels; mixed-label groups use alphabetical first label as split stratum only",
        "conflicting_duplicate_labels": report["conflicting_duplicate_labels"],
        "image_size": [224, 224], "batch_size": 32, "pixel_range": [0, 255],
        "class_mapping": CLASS_MAPPING,
        "splits": {name: {"total": len(rows), "class_counts": dict(sorted(Counter(row["class_name"] for row in rows).items()))}
                   for name, rows in splits.items()},
    }
    write_json(processed_dir / "split_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data/raw/dataset-resized")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    args = parser.parse_args()
    prepare(args.dataset_dir, args.processed_dir)


if __name__ == "__main__":
    main()
