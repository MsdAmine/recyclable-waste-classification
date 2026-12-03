"""Shared class balancing, callbacks, and isolated training artifacts."""

import csv
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import tensorflow as tf

from src.data.download import PROJECT_ROOT, write_json
from src.data.prepare import CLASS_MAPPING
from src.models.custom_cnn import build_custom_cnn


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models/custom_cnn"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports/figures"


def calculate_class_weights(labels):
    """Balanced weights N / (6 * class_count), using training labels only."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Training labels must be a nonempty one-dimensional integer array")
    if np.any(labels < 0) or np.any(labels >= 6):
        raise ValueError("Training labels must be in [0, 5]")
    counts = np.bincount(labels, minlength=6)
    if np.any(counts == 0):
        raise ValueError("Training labels must include all six classes")
    return {index: float(labels.size / (6 * count)) for index, count in enumerate(counts)}


def create_callbacks(output_dir):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, mode="min", restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, mode="min"),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(Path(output_dir) / "best_model.keras"),
            monitor="val_loss", mode="min", save_best_only=True,
        ),
    ]


def train_model(train_dataset, validation_dataset, training_labels, *, output_dir,
                figures_dir, epochs=25, batch_size=32, learning_rate=0.001,
                manifest_checksums=None, run_type="synthetic", validation_samples=None):
    """Fit the baseline and write actual results; synthetic runs require isolation.

    Callers supply only training and validation datasets. Existing run artifacts
    are never overwritten. No test dataset is accepted or evaluated.
    """
    if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    if run_type not in {"full_training", "synthetic"}:
        raise ValueError("Unknown run_type")
    output_dir, figures_dir = Path(output_dir).resolve(), Path(figures_dir).resolve()
    if run_type == "synthetic":
        for path, protected in ((output_dir, DEFAULT_OUTPUT_DIR), (figures_dir, DEFAULT_FIGURES_DIR)):
            protected = protected.resolve()
            if path == protected or path.is_relative_to(protected) or protected.is_relative_to(path):
                raise ValueError("Synthetic runs must use isolated output and figure directories")
    artifacts = [output_dir / name for name in ("best_model.keras", "history.csv", "training_summary.json")]
    artifacts += [figures_dir / f"custom_cnn_{metric}.png" for metric in ("accuracy", "loss")]
    if any(path.exists() for path in artifacts):
        raise FileExistsError("Training artifacts already exist; choose a new output directory")
    weights = calculate_class_weights(training_labels)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    model = build_custom_cnn()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    history = model.fit(
        train_dataset, validation_data=validation_dataset, epochs=epochs,
        class_weight=weights, callbacks=create_callbacks(output_dir), verbose=2,
    ).history
    duration = time.perf_counter() - started
    best_index = int(np.argmin(history["val_loss"]))
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", *history])
        writer.writerows([index + 1, *(history[key][index] for key in history)]
                         for index in range(len(history["loss"])))
    for metric in ("accuracy", "loss"):
        figure, axis = plt.subplots(figsize=(7, 4))
        epoch_numbers = range(1, len(history[metric]) + 1)
        axis.plot(epoch_numbers, history[metric], label="Training")
        axis.plot(epoch_numbers, history[f"val_{metric}"], label="Validation")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"Custom CNN {metric} ({run_type})")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figures_dir / f"custom_cnn_{metric}.png", dpi=150)
        plt.close(figure)
    summary = {
        "run_type": run_type, "seed": 42, "max_epochs": epochs,
        "epochs_completed": len(history["loss"]), "batch_size": batch_size,
        "optimizer": "Adam", "initial_learning_rate": learning_rate,
        "final_learning_rate": float(model.optimizer.learning_rate.numpy()),
        "loss": "SparseCategoricalCrossentropy", "input_shape": [224, 224, 3],
        "normalization": "Rescaling(1/255) inside saved model", "dropout": 0.3,
        "class_mapping": CLASS_MAPPING, "class_weights": weights,
        "training_samples": len(training_labels), "validation_samples": validation_samples,
        "training_class_counts": np.bincount(training_labels, minlength=6).tolist(),
        "duration_seconds": duration, "model_parameters": model.count_params(),
        "model_config": model.get_config(),
        "best_epoch": best_index + 1,
        "best_epoch_validation_metrics": {
            "loss": float(history["val_loss"][best_index]),
            "accuracy": float(history["val_accuracy"][best_index]),
        },
        "callbacks": {
            "early_stopping": {"monitor": "val_loss", "patience": 5, "restore_best_weights": True},
            "reduce_lr": {"monitor": "val_loss", "patience": 2, "factor": 0.5},
            "checkpoint": {"monitor": "val_loss", "save_best_only": True},
        },
        "manifest_checksums": manifest_checksums or {},
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__},
        "test_split_evaluated": False,
    }
    write_json(output_dir / "training_summary.json", summary)
    return model, summary
