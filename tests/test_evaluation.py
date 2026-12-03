"""Synthetic-only evaluation tests; no real checkpoints or held-out images."""

import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from src.data.download import sha256_file, write_json
from src.data.prepare import CLASS_MAPPING
from src.evaluation import evaluate_models as evaluation
from src.evaluation.utils import (
    benchmark_cpu, calculate_metrics, collect_predictions, prediction_records,
    save_model_figures, select_misclassified, validate_probabilities,
)


def test_known_metrics_confusion_and_crossentropy():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([[.8, .2, 0, 0, 0, 0], [.4, .6, 0, 0, 0, 0],
                              [.2, .8, 0, 0, 0, 0], [.1, .9, 0, 0, 0, 0]])
    metrics = calculate_metrics(labels, probabilities)
    assert metrics["accuracy"] == .75
    assert metrics["macro_precision"] == pytest.approx(5 / 18)
    assert metrics["macro_recall"] == pytest.approx(.25)
    assert metrics["macro_f1"] == pytest.approx(11 / 45)
    assert metrics["weighted_precision"] == pytest.approx(5 / 6)
    assert metrics["weighted_recall"] == .75
    assert metrics["weighted_f1"] == pytest.approx(11 / 15)
    assert metrics["sparse_categorical_crossentropy"] == pytest.approx(-np.log([.8, .4, .8, .9]).mean(), abs=1e-6)
    matrix = np.asarray(metrics["confusion_matrix"])
    normalized = np.asarray(metrics["normalized_confusion_matrix"])
    assert matrix.shape == normalized.shape == (6, 6)
    np.testing.assert_array_equal(matrix[:2, :2], [[1, 1], [0, 2]])
    np.testing.assert_allclose(normalized[:2].sum(axis=1), 1)
    assert not normalized[2:].any()
    for name in list(CLASS_MAPPING)[2:]:
        assert metrics["per_class"][name] == {"precision": 0, "recall": 0, "f1-score": 0, "support": 0}


@pytest.mark.parametrize("values", [np.zeros((2, 5)), np.ones((2, 6)), np.full((2, 6), np.nan),
                                     np.full((2, 6), np.inf), np.array([[-.1, 1.1, 0, 0, 0, 0]] * 2)])
def test_invalid_model_outputs(values):
    with pytest.raises(ValueError):
        validate_probabilities(values, 2)


def test_alignment_and_class_probability_order():
    rows = [{"path": "glass/b.png", "class_name": "glass", "class_index": "1"},
            {"path": "cardboard/a.png", "class_name": "cardboard", "class_index": "0"}]

    class SyntheticModel:
        def __call__(self, images, training=False):
            assert training is False
            return tf.one_hot(tf.cast(images[:, 0, 0, 0], tf.int32), 6)

    images = np.zeros((2, 224, 224, 3), dtype=np.float32)
    images[0] = 1
    dataset = [(tf.constant(images[:1]), tf.constant([1])), (tf.constant(images[1:]), tf.constant([0]))]
    probabilities, reference = collect_predictions(SyntheticModel(), dataset, rows)
    records = prediction_records(rows, probabilities)
    assert [row["path"] for row in records] == [row["path"] for row in rows]
    assert records[0]["probability_glass"] == records[1]["probability_cardboard"] == 1
    assert all(row["correct"] for row in records)
    assert reference.shape == (1, 224, 224, 3)
    with pytest.raises(ValueError, match="labels/order"):
        collect_predictions(SyntheticModel(), [(tf.constant(images), tf.constant([0, 1]))], rows)
    with pytest.raises(ValueError, match="count"):
        collect_predictions(SyntheticModel(), dataset[:1], rows)
    with pytest.raises(ValueError, match="mapping"):
        prediction_records([dict(rows[0], class_index="2")], probabilities[:1])


def test_misclassification_selection_and_empty_error_grid(tmp_path):
    rows = [{"path": f"{name}/{index}.png", "class_name": name, "class_index": str(index)} for index, name in enumerate(CLASS_MAPPING)]
    records = prediction_records(rows, np.eye(6)[[1, 0, 2, 3, 4, 5]])
    assert select_misclassified(records) == select_misclassified(list(reversed(records)))
    assert len(select_misclassified(records)) == 2
    assert len(select_misclassified(records, limit=1)) == 1
    correct = prediction_records(rows, np.eye(6))
    assert select_misclassified(correct) == []
    # No image files exist: the no-error grid must not attempt to load any.
    save_model_figures("synthetic", calculate_metrics(np.arange(6), np.eye(6)), correct, tmp_path, tmp_path)
    assert (tmp_path / "synthetic_misclassified.png").is_file()


def test_cpu_benchmark_warmup_and_repetition():
    calls = []

    class SyntheticModel:
        def __call__(self, image, training=False):
            assert image.shape == (1, 224, 224, 3) and training is False
            calls.append(1)
            return tf.ones((1, 6)) / 6

    latency = benchmark_cpu(SyntheticModel(), tf.zeros((1, 224, 224, 3)), warmup=2, repeats=3)
    assert len(calls) == 5
    assert set(latency) == {"mean_ms", "median_ms", "p95_ms"}
    assert all(value > 0 for value in latency.values())


@pytest.fixture
def synthetic_project(tmp_path):
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    write_json(processed / "class_mapping.json", CLASS_MAPPING)
    for split_index, split in enumerate(("train", "validation", "test")):
        rows = []
        for index, name in enumerate(CLASS_MAPPING):
            relative = f"{name}/{split}.png"
            image_path = tmp_path / "data/raw/dataset-resized" / relative
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (split_index * 70, index * 30, 127)).save(image_path)
            digest = sha256_file(image_path)
            rows.append({"path": relative, "class_name": name, "class_index": index,
                         "sha256": digest, "pixel_sha256": digest})
        evaluation.write_csv(processed / f"{split}.csv", rows)
    checksums = {name: sha256_file(processed / name) for name in ("train.csv", "validation.csv", "class_mapping.json")}
    for name in evaluation.MODEL_NAMES:
        directory = tmp_path / "models" / name
        directory.mkdir(parents=True)
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(224, 224, 3)),
            tf.keras.layers.Rescaling(1 / 255 if name == "custom_cnn" else 1 / 127.5,
                                     offset=0 if name == "custom_cnn" else -1, name="rescaling"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(6, activation="softmax", kernel_initializer="zeros", bias_initializer="zeros"),
        ])
        model.save(directory / "best_model.keras")
        summary = {"run_type": "full_training", "seed": 42, "test_split_evaluated": False,
                   "class_mapping": CLASS_MAPPING, "manifest_checksums": checksums,
                   "training_samples": 6, "validation_samples": 6, "training_class_counts": [1] * 6,
                   "duration_seconds": 1.0, "best_epoch": 1}
        if name == "custom_cnn":
            summary.update({"model_parameters": model.count_params(), "epochs_completed": 1,
                            "best_epoch_validation_metrics": {"loss": .7, "accuracy": .6}})
            history = [{"epoch": 1, "val_loss": .7, "val_accuracy": .6}]
        else:
            summary.update({"parameters": model.count_params(), "selected_stage": "stage2",
                            "pretrained_weight_source": "tf.keras.applications.MobileNetV2 ImageNet weights",
                            "validation_metrics": {"validation_loss": .3, "validation_accuracy": .8},
                            "stages": {stage: {"best_epoch": 1, "epochs_completed": 1, "validation_loss": loss, "validation_accuracy": accuracy}
                                       for stage, loss, accuracy in (("stage1", .4, .7), ("stage2", .3, .8))}})
            history = [{"stage": stage, "stage_epoch": 1, "epoch": index + 1, "val_loss": loss, "val_accuracy": accuracy}
                       for index, (stage, loss, accuracy) in enumerate((("stage1", .4, .7), ("stage2", .3, .8)))]
            for stage in ("stage1", "stage2"):
                shutil.copyfile(directory / "best_model.keras", directory / f"{stage}_best.keras")
        write_json(directory / "training_summary.json", summary)
        evaluation.write_csv(directory / "history.csv", history)
    return tmp_path


@pytest.mark.parametrize("change", ["mapping", "checksum", "synthetic", "history", "selected_stage"])
def test_training_provenance_rejects_inconsistent_artifacts(synthetic_project, change):
    root = synthetic_project
    path = root / "models/mobilenet_v2/training_summary.json"
    summary = json.loads(path.read_text())
    if change == "mapping":
        summary["class_mapping"] = {"glass": 0}
    elif change == "checksum":
        summary["manifest_checksums"]["train.csv"] = "0" * 64
    elif change == "synthetic":
        summary["run_type"] = "synthetic"
    elif change == "history":
        summary["stages"]["stage1"]["validation_loss"] = .1
    else:
        summary["selected_stage"] = "stage1"
    write_json(path, summary)
    with pytest.raises(ValueError):
        evaluation.validate_provenance(root, expected_test_samples=6)


def test_synthetic_evaluation_artifacts_and_overwrite_protection(synthetic_project):
    root = synthetic_project
    protected = {str(path): sha256_file(path) for path in (root / "models").rglob("*") if path.is_file()}
    summary = evaluation.evaluate_models(root, warmup=1, repeats=2, expected_test_samples=6)
    output, figures = root / "reports/evaluation", root / "reports/figures"
    assert summary["sample_count"] == 6 and summary["batch_size"] == 32
    assert summary["benchmark"]["device"] == "/CPU:0"
    assert summary["benchmark"]["repeats"] == 2
    assert all(path.is_file() for path in evaluation.artifact_paths(output, figures))
    for name in evaluation.MODEL_NAMES:
        predictions = evaluation.read_csv(output / f"{name}_predictions.csv")
        assert len(predictions) == 6
        assert [row["path"] for row in predictions] == [row["path"] for row in evaluation.read_csv(root / "data/processed/test.csv")]
        assert len([key for key in predictions[0] if key.startswith("probability_")]) == 6
        metrics = json.loads((output / f"{name}_metrics.json").read_text())
        assert metrics["accuracy"] == pytest.approx(1 / 6)
        assert metrics["sample_count"] == 6
    assert protected == {path: sha256_file(path) for path in protected}
    with pytest.raises(FileExistsError):
        evaluation.evaluate_models(root, expected_test_samples=6)
    with pytest.raises(ValueError, match="separate"):
        evaluation.evaluate_models(root, output_dir=root / "models", expected_test_samples=6)


def test_cli_validation_only_never_evaluates(monkeypatch, capsys):
    monkeypatch.setattr(evaluation, "validate_provenance", lambda: ([{}] * 379, {}, {}))

    def forbidden(**kwargs):
        pytest.fail("Validation-only must not evaluate")

    monkeypatch.setattr(evaluation, "evaluate_models", forbidden)
    evaluation.main(["--validate-only"])
    assert json.loads(capsys.readouterr().out)["status"] == "provenance_validated_evaluation_pending"


def test_cli_passes_evaluation_options(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(evaluation, "evaluate_models", lambda **kwargs: calls.append(kwargs) or {"synthetic": True})
    evaluation.main(["--output-dir", str(tmp_path / "evaluation"), "--figures-dir", str(tmp_path / "figures"), "--warmup", "2", "--repeats", "3"])
    assert calls == [{"output_dir": tmp_path / "evaluation", "figures_dir": tmp_path / "figures", "warmup": 2, "repeats": 3}]
    with pytest.raises(SystemExit):
        evaluation.main(["--repeats", "0"])
