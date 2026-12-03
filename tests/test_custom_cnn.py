"""Baseline architecture and isolated synthetic training checks; no real fitting."""

import csv
import json

import numpy as np
import pytest
import tensorflow as tf

from src.models.custom_cnn import build_custom_cnn
from src.training import train_cnn
from src.training.utils import (
    DEFAULT_FIGURES_DIR, DEFAULT_OUTPUT_DIR, calculate_class_weights,
    create_callbacks, train_model,
)


def test_architecture_shapes_and_normalization():
    model = build_custom_cnn()
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 6)
    assert [layer.filters for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)] == [16, 32, 64, 128]
    block_types = (tf.keras.layers.Conv2D, tf.keras.layers.BatchNormalization,
                   tf.keras.layers.ReLU, tf.keras.layers.MaxPooling2D)
    for index in range(4):
        block = model.layers[1 + index * 4:5 + index * 4]
        assert all(isinstance(layer, expected) for layer, expected in zip(block, block_types))
        assert block[0].kernel_size == (3, 3) and block[0].padding == "same"
    np.testing.assert_allclose(model.get_layer("rescaling")(tf.constant([0., 255.])), [0., 1.])
    assert model.get_layer("dense").units == 128
    assert model.get_layer("dropout").rate == 0.3
    assert model.count_params() == 115686
    probabilities = model(tf.ones((2, 224, 224, 3)) * 255, training=False).numpy()
    assert probabilities.shape == (2, 6)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_balanced_class_weights_use_label_frequencies():
    labels = [0, 0, 0, 1, 2, 3, 4, 5]
    weights = calculate_class_weights(labels)
    assert weights[0] == pytest.approx(8 / 18)
    assert all(weights[index] == pytest.approx(8 / 6) for index in range(1, 6))
    assert sum(weights[label] for label in labels) == pytest.approx(len(labels))


@pytest.mark.parametrize("labels", [[], [0, 1], [-1, 0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 6], [0., 1., 2., 3., 4., 5.]])
def test_invalid_class_weight_labels_are_rejected(labels):
    with pytest.raises(ValueError):
        calculate_class_weights(labels)


def test_callbacks_follow_validation_loss(tmp_path):
    early, reduce, checkpoint = create_callbacks(tmp_path)
    assert early.monitor == reduce.monitor == checkpoint.monitor == "val_loss"
    assert early.patience == 5 and early.restore_best_weights
    assert reduce.patience == 2 and reduce.factor == 0.5
    assert checkpoint.save_best_only and not checkpoint.save_weights_only
    assert checkpoint.filepath.endswith("best_model.keras")


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("custom-cnn-synthetic")
    images = np.random.default_rng(42).uniform(0, 255, (6, 224, 224, 3)).astype("float32")
    labels = np.arange(6, dtype="int32")
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    train = tf.data.Dataset.from_tensor_slices((images, labels)).batch(3).with_options(options)
    validation = tf.data.Dataset.from_tensor_slices((images[:2], labels[:2])).batch(2).with_options(options)
    model, summary = train_model(
        train, validation, labels, output_dir=root / "models", figures_dir=root / "figures",
        epochs=1, batch_size=3, learning_rate=0.001, validation_samples=2,
    )
    return root, model, summary, images[:2]


def test_minimal_synthetic_training_and_artifacts(synthetic_run):
    root, model, summary, _ = synthetic_run
    assert summary["run_type"] == "synthetic"
    assert summary["epochs_completed"] == summary["best_epoch"] == 1
    assert summary["model_parameters"] == model.count_params()
    assert summary["training_samples"] == 6 and summary["validation_samples"] == 2
    assert summary["duration_seconds"] > 0
    assert not summary["test_split_evaluated"]
    assert np.isfinite(list(summary["best_epoch_validation_metrics"].values())).all()
    assert json.loads((root / "models/training_summary.json").read_text())["seed"] == 42
    with (root / "models/history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["epoch"] == "1"
    for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
        assert np.isfinite(float(rows[0][key]))
    for metric in ("accuracy", "loss"):
        assert (root / f"figures/custom_cnn_{metric}.png").read_bytes().startswith(b"\x89PNG")


def test_serialization_reload_consistency(synthetic_run):
    root, model, _, images = synthetic_run
    restored = tf.keras.models.load_model(root / "models/best_model.keras")
    assert isinstance(restored.get_layer("rescaling"), tf.keras.layers.Rescaling)
    np.testing.assert_allclose(model(images, training=False), restored(images, training=False), atol=1e-6)


@pytest.mark.parametrize("protected", ["models", "figures"])
def test_smoke_outputs_cannot_target_full_training_paths(tmp_path, protected):
    with pytest.raises(ValueError, match="isolated"):
        train_model(
            None, None, list(range(6)),
            output_dir=DEFAULT_OUTPUT_DIR if protected == "models" else tmp_path / "models",
            figures_dir=DEFAULT_FIGURES_DIR if protected == "figures" else tmp_path / "figures",
        )


def test_existing_artifacts_cannot_be_overwritten(synthetic_run):
    root, _, _, _ = synthetic_run
    checkpoint = root / "models/best_model.keras"
    before = checkpoint.read_bytes()
    with pytest.raises(FileExistsError):
        train_model(None, None, list(range(6)), output_dir=root / "models", figures_dir=root / "figures")
    assert checkpoint.read_bytes() == before


def test_cli_uses_only_train_and_validation_and_records_checksums(tmp_path, monkeypatch):
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    mapping = {name: i for i, name in enumerate(["cardboard", "glass", "metal", "paper", "plastic", "trash"])}
    (processed / "class_mapping.json").write_text(json.dumps(mapping))
    for split in ("train", "validation"):
        (processed / f"{split}.csv").write_text("class_index\n0\n1\n2\n3\n4\n5\n")
    called = []

    def dataset(split, **kwargs):
        called.append((split, kwargs))
        return split

    def fit(train, validation, labels, **kwargs):
        assert train == "train" and validation == "validation"
        assert labels == list(range(6))
        assert kwargs["epochs"] == 2 and kwargs["batch_size"] == 4
        assert kwargs["learning_rate"] == 0.002
        assert kwargs["run_type"] == "full_training"
        assert kwargs["figures_dir"] == tmp_path / "output/figures"
        assert set(kwargs["manifest_checksums"]) == {"train.csv", "validation.csv", "class_mapping.json"}
        assert all(len(digest) == 64 for digest in kwargs["manifest_checksums"].values())
        return None, {"mocked": True}

    monkeypatch.setattr(train_cnn, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train_cnn, "build_dataset", dataset)
    monkeypatch.setattr(train_cnn, "train_model", fit)
    train_cnn.main(["--epochs", "2", "--batch-size", "4", "--learning-rate", "0.002", "--output-dir", str(tmp_path / "output")])
    assert [split for split, _ in called] == ["train", "validation"]
    assert all(options == {"batch_size": 4, "seed": 42} for _, options in called)
