"""Train the baseline on existing train/validation manifests, never the test split."""

import argparse
import csv
import json
from pathlib import Path

import tensorflow as tf

from src.data.download import PROJECT_ROOT, sha256_file
from src.data.pipeline import build_dataset
from src.data.prepare import CLASS_MAPPING
from src.training.utils import DEFAULT_FIGURES_DIR, DEFAULT_OUTPUT_DIR, train_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("epochs, batch size, and learning rate must be positive and finite")
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    processed_dir = PROJECT_ROOT / "data/processed"
    mapping_path = processed_dir / "class_mapping.json"
    if json.loads(mapping_path.read_text(encoding="utf-8")) != CLASS_MAPPING:
        raise ValueError("Existing class mapping differs from the six alphabetical classes")
    checksums = {name: sha256_file(processed_dir / name)
                 for name in ("train.csv", "validation.csv", "class_mapping.json")}
    rows = {}
    for split in ("train", "validation"):
        with (processed_dir / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
            rows[split] = list(csv.DictReader(stream))
    train = build_dataset("train", batch_size=args.batch_size, seed=42)
    validation = build_dataset("validation", batch_size=args.batch_size, seed=42)
    figures_dir = (DEFAULT_FIGURES_DIR if args.output_dir.resolve() == DEFAULT_OUTPUT_DIR.resolve()
                   else args.output_dir / "figures")
    _, summary = train_model(
        train, validation, [int(row["class_index"]) for row in rows["train"]],
        output_dir=args.output_dir, figures_dir=figures_dir, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        manifest_checksums=checksums, run_type="full_training",
        validation_samples=len(rows["validation"]),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
