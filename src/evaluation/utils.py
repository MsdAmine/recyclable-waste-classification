"""Metrics, aligned prediction collection, plots and CPU latency measurements."""

import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import tensorflow as tf

from src.data.prepare import CLASS_MAPPING


CLASSES = list(CLASS_MAPPING)


def validate_probabilities(probabilities, count):
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (count, 6) or not np.isfinite(values).all():
        raise ValueError("Model outputs must be finite probabilities with shape (samples, 6)")
    if np.any(values < 0) or np.any(values > 1) or not np.allclose(values.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Model outputs must be probabilities in [0,1] summing to one")
    return values


def calculate_metrics(labels, probabilities):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not labels.size or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels > 5)):
        raise ValueError("Labels must be a nonempty integer vector in [0,5]")
    probabilities = validate_probabilities(probabilities, len(labels))
    predicted = probabilities.argmax(axis=1)
    metrics = {"sample_count": len(labels), "accuracy": float(accuracy_score(labels, predicted))}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predicted, labels=range(6), average=average, zero_division=0,
        )
        metrics.update({f"{average}_precision": float(precision), f"{average}_recall": float(recall), f"{average}_f1": float(f1)})
    report = classification_report(labels, predicted, labels=range(6), target_names=CLASSES, output_dict=True, zero_division=0)
    raw = confusion_matrix(labels, predicted, labels=range(6))
    normalized = np.divide(raw, raw.sum(axis=1, keepdims=True), out=np.zeros_like(raw, dtype=float), where=raw.sum(axis=1, keepdims=True) != 0)
    # Keras's probability clipping matches the requested unweighted sparse loss.
    loss = tf.keras.losses.SparseCategoricalCrossentropy()(labels, probabilities)
    metrics.update({"sparse_categorical_crossentropy": float(loss.numpy()),
                    "per_class": {name: report[name] for name in CLASSES},
                    "confusion_matrix": raw.tolist(), "normalized_confusion_matrix": normalized.tolist()})
    return metrics


def collect_predictions(model, dataset, rows):
    """Consume batches once, matching each batch's labels to manifest offsets."""
    probabilities, offset, reference = [], 0, None
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Repeated manifest image paths")
    for images, labels in dataset:
        actual = np.asarray(labels)
        expected = np.asarray([int(row["class_index"]) for row in rows[offset:offset + len(actual)]])
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError("Dataset labels/order disagree with the manifest")
        if reference is None:
            reference = tf.identity(images[:1])
        values = model(images, training=False).numpy()
        probabilities.append(validate_probabilities(values, len(actual)))
        offset += len(actual)
    if offset != len(rows) or not offset:
        raise ValueError("Prediction count differs from manifest sample count")
    return np.concatenate(probabilities), reference


def prediction_records(rows, probabilities):
    probabilities = validate_probabilities(probabilities, len(rows))
    records = []
    for row, values in zip(rows, probabilities):
        actual, predicted = int(row["class_index"]), int(values.argmax())
        if row["class_name"] not in CLASS_MAPPING or CLASS_MAPPING[row["class_name"]] != actual:
            raise ValueError("Manifest class name/index disagree with alphabetical mapping")
        records.append({"path": row["path"], "actual_class": row["class_name"], "actual_index": actual,
                        "predicted_class": CLASSES[predicted], "predicted_index": predicted,
                        "confidence": float(values[predicted]), "correct": actual == predicted,
                        **{f"probability_{name}": float(values[index]) for index, name in enumerate(CLASSES)}})
    return records


def select_misclassified(records, limit=12):
    """Choose the first error per true class, then fill by path, deterministically."""
    errors = sorted((row for row in records if not row["correct"]), key=lambda row: row["path"])
    selected = []
    for name in CLASSES:
        first = next((row for row in errors if row["actual_class"] == name), None)
        if first is not None and len(selected) < limit:
            selected.append(first)
    for row in errors:
        if row not in selected and len(selected) < limit:
            selected.append(row)
    return selected


def benchmark_cpu(model, image, warmup=5, repeats=30):
    if warmup < 1 or repeats < 1:
        raise ValueError("Benchmark warmup and repeats must be positive")
    with tf.device("/CPU:0"):
        image = tf.identity(image)
        for _ in range(warmup):
            model(image, training=False).numpy()
        milliseconds = []
        for _ in range(repeats):
            started = time.perf_counter()
            model(image, training=False).numpy()
            milliseconds.append((time.perf_counter() - started) * 1000)
    return {"mean_ms": float(np.mean(milliseconds)), "median_ms": float(np.median(milliseconds)),
            "p95_ms": float(np.percentile(milliseconds, 95))}


def save_model_figures(name, metrics, records, dataset_dir, figures_dir):
    for key, suffix in (("confusion_matrix", "confusion_matrix"), ("normalized_confusion_matrix", "normalized_confusion_matrix")):
        matrix = np.asarray(metrics[key])
        figure, axis = plt.subplots(figsize=(8, 6))
        plotted = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if key.startswith("normalized") else None)
        figure.colorbar(plotted, ax=axis)
        axis.set(xticks=range(6), yticks=range(6), xticklabels=CLASSES, yticklabels=CLASSES,
                 xlabel="Predicted class", ylabel="Actual class", title=f"{name}: {suffix.replace('_', ' ')}")
        for (row, column), value in np.ndenumerate(matrix):
            axis.text(column, row, f"{value:.2f}" if key.startswith("normalized") else str(value), ha="center", va="center")
        figure.tight_layout()
        figure.savefig(figures_dir / f"{name}_{suffix}.png", dpi=150)
        plt.close(figure)
    errors = select_misclassified(records)
    figure, axes = plt.subplots(max(1, (len(errors) + 2) // 3), 3, figsize=(12, max(3, ((len(errors) + 2) // 3) * 3)), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, row in zip(axes.flat, errors):
        with Image.open(dataset_dir / row["path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"Actual: {row['actual_class']}\nPredicted: {row['predicted_class']} ({row['confidence']:.1%})")
    if not errors:
        axes.flat[0].text(.5, .5, "No misclassified images", ha="center")
    figure.suptitle(f"{name}: deterministic error examples")
    figure.tight_layout()
    figure.savefig(figures_dir / f"{name}_misclassified.png", dpi=120)
    plt.close(figure)


def save_comparison_figures(comparison, all_metrics, figures_dir):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    names = [row["model"] for row in comparison]
    for axis, key, label in zip(axes, ("accuracy", "macro_f1", "latency_median_ms"), ("Test accuracy", "Test macro F1", "CPU median latency (ms)")):
        axis.bar(names, [row[key] for row in comparison])
        axis.set_title(label)
        if key != "latency_median_ms":
            axis.set_ylim(0, 1)
    figure.tight_layout()
    figure.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(9, 4))
    positions = np.arange(6)
    width = .7 / len(names)
    for index, name in enumerate(names):
        axis.bar(positions + (index - (len(names) - 1) / 2) * width,
                 [all_metrics[name]["per_class"][label]["f1-score"] for label in CLASSES], width=width, label=name)
    axis.set(xticks=positions, xticklabels=CLASSES, ylim=(0, 1), ylabel="Test F1-score")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures_dir / "per_class_f1_comparison.png", dpi=150)
    plt.close(figure)


def save_training_figures(name, history, figures_dir):
    """Plot the validated, recorded history without fitting or smoothing."""
    epochs = [int(row["epoch"]) for row in history]
    transition = next((int(row["epoch"]) - .5 for row in history if row.get("stage") == "stage2"), None)
    for metric in ("accuracy", "loss"):
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(epochs, [float(row[metric]) for row in history], label="Training")
        axis.plot(epochs, [float(row[f"val_{metric}"]) for row in history], label="Validation")
        if transition is not None:
            axis.axvline(transition, linestyle="--", color="gray", label="Fine-tuning begins")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"{name}: recorded training {metric}")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figures_dir / f"{name}_{metric}.png", dpi=150)
        plt.close(figure)
