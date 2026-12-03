"""Two-stage MobileNetV2 training using train/validation data only."""

import argparse
import csv
import json
from pathlib import Path
import platform
import shutil
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import tensorflow as tf

from src.data.download import PROJECT_ROOT, sha256_file, write_json
from src.data.pipeline import build_dataset
from src.data.prepare import CLASS_MAPPING
from src.models.mobilenet_v2 import build_mobilenet_v2, configure_fine_tuning
from src.training.utils import calculate_class_weights


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models/mobilenet_v2"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports/figures"
STAGES = ("stage1", "stage2")


def select_best_stage(histories):
    """Choose the minimum observed val_loss; ties favor feature extraction."""
    results = {}
    for stage in STAGES:
        losses = np.asarray(histories[stage]["val_loss"], dtype=float)
        if not losses.size or not np.isfinite(losses).all():
            raise ValueError(f"Missing or non-finite validation loss in {stage}")
        index = int(np.argmin(losses))
        results[stage] = {"best_epoch": index + 1, "validation_loss": float(losses[index]),
                          "validation_accuracy": float(histories[stage]["val_accuracy"][index])}
    selected = min(STAGES, key=lambda stage: results[stage]["validation_loss"])
    return selected, results


def stage_callbacks(checkpoint):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, mode="min", restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, mode="min"),
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", mode="min", save_best_only=True),
    ]


def train_mobilenet(train_dataset, validation_dataset, training_labels, *, output_dir,
                    figures_dir, stage1_epochs=10, stage2_epochs=10,
                    stage1_learning_rate=0.001, stage2_learning_rate=0.00001,
                    batch_size=32, fine_tune_layers=30, weights=None,
                    run_type="synthetic", manifest_checksums=None, validation_samples=None):
    """Run both stages; synthetic fitting requires offline weights and isolation."""
    rates = (stage1_learning_rate, stage2_learning_rate)
    if min(stage1_epochs, stage2_epochs, batch_size, fine_tune_layers) < 1 or any(not np.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError("Epochs, batch size, fine-tuning layer count, and learning rates must be positive")
    if run_type not in {"synthetic", "full_training"}:
        raise ValueError("Unknown run_type")
    if run_type == "synthetic" and weights is not None:
        raise ValueError("Synthetic runs require weights=None; downloads are disabled")
    output_dir, figures_dir = Path(output_dir).resolve(), Path(figures_dir).resolve()
    cnn_dir = (PROJECT_ROOT / "models/custom_cnn").resolve()
    protected = [cnn_dir]
    if run_type == "synthetic":
        protected.append(DEFAULT_OUTPUT_DIR.resolve())
    for directory in protected:
        if output_dir == directory or output_dir.is_relative_to(directory) or directory.is_relative_to(output_dir):
            raise ValueError("Use an isolated model output directory")
    if run_type == "synthetic":
        directory = DEFAULT_FIGURES_DIR.resolve()
        if figures_dir == directory or figures_dir.is_relative_to(directory) or directory.is_relative_to(figures_dir):
            raise ValueError("Synthetic figures require an isolated directory")
    artifacts = [output_dir / name for name in ("best_model.keras", "stage1_best.keras", "stage2_best.keras", "history.csv", "training_summary.json")]
    artifacts += [figures_dir / f"mobilenet_v2_{metric}.png" for metric in ("accuracy", "loss")]
    if any(path.exists() for path in artifacts):
        raise FileExistsError("Training artifacts already exist; choose a new output directory")
    class_weights = calculate_class_weights(training_labels)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    model = build_mobilenet_v2(weights=weights)
    if fine_tune_layers > len(model.get_layer("backbone").layers):
        raise ValueError("Fine-tuning layer count exceeds backbone length")
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    histories, stage_details = {}, {}
    total_started = time.perf_counter()
    for stage, epochs, rate in zip(STAGES, (stage1_epochs, stage2_epochs), rates):
        if stage == "stage2":
            # Load minimum-val_loss stage 1 weights, not the final epoch state.
            model = tf.keras.models.load_model(output_dir / "stage1_best.keras", compile=False)
            configure_fine_tuning(model, fine_tune_layers)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )
        trainable_count = sum(int(np.prod(variable.shape)) for variable in model.trainable_weights)
        started = time.perf_counter()
        histories[stage] = model.fit(
            train_dataset, validation_data=validation_dataset, epochs=epochs,
            class_weight=class_weights, callbacks=stage_callbacks(output_dir / f"{stage}_best.keras"),
            shuffle=False, verbose=2,
        ).history
        stage_details[stage] = {
            "max_epochs": epochs, "epochs_completed": len(histories[stage]["loss"]),
            "initial_learning_rate": rate, "final_learning_rate": float(model.optimizer.learning_rate.numpy()),
            "duration_seconds": time.perf_counter() - started,
            "parameters": model.count_params(), "trainable_parameters": trainable_count,
        }
    selected, best_metrics = select_best_stage(histories)
    shutil.copy2(output_dir / f"{selected}_best.keras", output_dir / "best_model.keras")
    fields = list(dict.fromkeys(key for history in histories.values() for key in history))
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["stage", "stage_epoch", "epoch", *fields])
        writer.writeheader()
        total_epoch = 0
        for stage in STAGES:
            history = histories[stage]
            for index in range(len(history["loss"])):
                total_epoch += 1
                writer.writerow({"stage": stage, "stage_epoch": index + 1, "epoch": total_epoch,
                                 **{key: values[index] for key, values in history.items()}})
    for metric in ("accuracy", "loss"):
        figure, axis = plt.subplots(figsize=(7, 4))
        training = [value for stage in STAGES for value in histories[stage][metric]]
        validation = [value for stage in STAGES for value in histories[stage][f"val_{metric}"]]
        axis.plot(range(1, len(training) + 1), training, label="Training")
        axis.plot(range(1, len(validation) + 1), validation, label="Validation")
        axis.axvline(len(histories["stage1"]["loss"]) + 0.5, linestyle="--", color="gray", label="Fine-tuning begins")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"MobileNetV2 {metric} ({run_type})")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figures_dir / f"mobilenet_v2_{metric}.png", dpi=150)
        plt.close(figure)
    summary = {
        "run_type": run_type, "seed": 42, "batch_size": batch_size,
        "selected_stage": selected, "best_epoch": best_metrics[selected]["best_epoch"],
        "best_epoch_scope": "within selected stage", "validation_metrics": best_metrics[selected],
        "stages": {stage: {**stage_details[stage], **best_metrics[stage]} for stage in STAGES},
        "duration_seconds": time.perf_counter() - total_started,
        "parameters": model.count_params(), "fine_tune_layers": fine_tune_layers,
        "fine_tuned_layer_names": [layer.name for layer in model.get_layer("backbone").layers if layer.trainable],
        "optimizer": "Adam (new instance each stage)", "loss": "SparseCategoricalCrossentropy",
        "input_shape": [224, 224, 3], "normalization": "Rescaling(1/127.5, offset=-1) inside model",
        "alpha": 1.0, "include_top": False, "dense_units": 128, "dropout": 0.3,
        "pretrained_weight_source": "tf.keras.applications.MobileNetV2 ImageNet weights" if weights == "imagenet" else None,
        "batch_normalization": "frozen; backbone called with training=False in both stages",
        "class_mapping": CLASS_MAPPING, "class_weights": class_weights,
        "training_samples": len(training_labels), "validation_samples": validation_samples,
        "training_class_counts": np.bincount(training_labels, minlength=6).tolist(),
        "manifest_checksums": manifest_checksums or {},
        "callbacks": {"monitor": "val_loss", "early_stopping_patience": 3, "restore_best_weights": True,
                      "reduce_lr_patience": 2, "reduce_lr_factor": 0.5, "save_best_only": True},
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__},
        "test_split_evaluated": False,
    }
    write_json(output_dir / "training_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--stage1-learning-rate", type=float, default=0.001)
    parser.add_argument("--stage2-learning-rate", type=float, default=0.00001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fine-tune-layers", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if min(args.stage1_epochs, args.stage2_epochs, args.batch_size, args.fine_tune_layers) < 1 or any(
        not np.isfinite(rate) or rate <= 0 for rate in (args.stage1_learning_rate, args.stage2_learning_rate)
    ):
        parser.error("Epochs, rates, batch size, and fine-tuning layer count must be positive and finite")
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    processed = PROJECT_ROOT / "data/processed"
    if json.loads((processed / "class_mapping.json").read_text(encoding="utf-8")) != CLASS_MAPPING:
        raise ValueError("Class mapping differs from the six alphabetical classes")
    checksums = {name: sha256_file(processed / name) for name in ("train.csv", "validation.csv", "class_mapping.json")}
    rows = {}
    for split in ("train", "validation"):
        with (processed / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
            rows[split] = list(csv.DictReader(stream))
    train = build_dataset("train", batch_size=args.batch_size, seed=42)
    validation = build_dataset("validation", batch_size=args.batch_size, seed=42)
    figures = DEFAULT_FIGURES_DIR if args.output_dir.resolve() == DEFAULT_OUTPUT_DIR.resolve() else args.output_dir / "figures"
    summary = train_mobilenet(
        train, validation, [int(row["class_index"]) for row in rows["train"]],
        output_dir=args.output_dir, figures_dir=figures, stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs, stage1_learning_rate=args.stage1_learning_rate,
        stage2_learning_rate=args.stage2_learning_rate, batch_size=args.batch_size,
        fine_tune_layers=args.fine_tune_layers, weights="imagenet", run_type="full_training",
        manifest_checksums=checksums, validation_samples=len(rows["validation"]),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
