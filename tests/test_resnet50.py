"""Offline ResNet50 checks; all fitting uses tiny synthetic datasets."""

import csv
import json

import numpy as np
import pytest
import tensorflow as tf

from src.data.download import sha256_file
from src.models.resnet50 import build_resnet50, configure_fine_tuning
from src.training import train_resnet50 as training


@pytest.fixture(scope="module", autouse=True)
def offline_backbone():
    original = tf.keras.applications.ResNet50

    def offline(**kwargs):
        assert kwargs["weights"] is None, "Tests must never request pretrained downloads"
        return original(**kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tf.keras.applications, "ResNet50", offline)
        yield


@pytest.fixture(autouse=True)
def release_models():
    yield
    tf.keras.backend.clear_session()


def test_model_normalization_probabilities_and_freezing():
    model = build_resnet50(weights=None)
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 6)
    assert model.inputs[0].dtype == "float32"
    assert model.count_params() == 23850758
    pixels = tf.constant([[[[0., 127.5, 255.], [255., 0., 127.5]]]])
    actual = model.get_layer("resnet50_preprocessing")(pixels)
    expected = tf.keras.applications.resnet50.preprocess_input(pixels)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_allclose(actual[0, 0, 0], [151.061, 10.721, -123.68], atol=1e-5)
    backbone = model.get_layer("backbone")
    assert not backbone.trainable and not backbone.trainable_weights
    assert model.get_layer("dense").units == 128 and model.get_layer("dropout").rate == 0.3
    output = model(tf.ones((1, 224, 224, 3)) * 127.5, training=False).numpy()
    assert output.shape == (1, 6) and np.isfinite(output).all()
    assert ((output >= 0) & (output <= 1)).all()
    np.testing.assert_allclose(output.sum(axis=1), 1., atol=1e-6)
    configure_fine_tuning(model, 30)
    assert backbone.trainable
    for index, layer in enumerate(backbone.layers):
        expected = index >= len(backbone.layers) - 30 and not isinstance(layer, tf.keras.layers.BatchNormalization)
        assert layer.trainable == expected
    config = next(layer for layer in model.get_config()["layers"] if layer["name"] == "backbone")
    assert config["inbound_nodes"][0]["kwargs"]["training"] is False
    for invalid in (0, len(backbone.layers) + 1):
        with pytest.raises(ValueError):
            configure_fine_tuning(model, invalid)


@pytest.mark.parametrize("first,second,expected", [(0.5, 0.8, "stage1"), (0.8, 0.4, "stage2"), (0.5, 0.5, "stage1")])
def test_best_checkpoint_selection(first, second, expected):
    histories = {"stage1": {"val_loss": [first + 1, first], "val_accuracy": [.1, .2]},
                 "stage2": {"val_loss": [second, second + 1], "val_accuracy": [.3, .2]}}
    selected, results = training.select_best_stage(histories)
    assert selected == expected
    assert results["stage1"]["best_epoch"] == 2
    assert results["stage2"]["best_epoch"] == 1


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("resnet50-synthetic")
    images = np.random.default_rng(42).uniform(0, 255, (6, 224, 224, 3)).astype("float32")
    labels = np.arange(6, dtype="int32")
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    train = tf.data.Dataset.from_tensor_slices((images, labels)).batch(2).with_options(options)
    validation = tf.data.Dataset.from_tensor_slices((images[:1], labels[:1])).batch(1).with_options(options)
    summary = training.train_resnet50(
        train, validation, labels, output_dir=root / "models", figures_dir=root / "figures",
        stage1_epochs=1, stage2_epochs=1, batch_size=2, weights=None, validation_samples=1,
        manifest_checksums={"train.csv": "synthetic-train", "validation.csv": "synthetic-validation",
                            "class_mapping.json": "synthetic-mapping"},
    )
    return root, summary, images[:1]


def test_synthetic_training_artifacts_and_serialization(synthetic_run):
    root, summary, images = synthetic_run
    assert summary["run_type"] == "synthetic" and summary["pretrained_weight_source"] is None
    assert summary["test_split_evaluated"] is False
    assert summary["training_samples"] == 6 and summary["validation_samples"] == 1
    assert summary["duration_seconds"] > 0
    assert summary["stages"]["stage1"]["trainable_parameters"] < summary["stages"]["stage2"]["trainable_parameters"]
    assert summary["stages"]["stage2"]["trainable_parameters"] < summary["parameters"]
    assert all(stage["epochs_completed"] == 1 for stage in summary["stages"].values())
    assert summary["stages"]["stage1"]["initial_learning_rate"] == .001
    assert summary["stages"]["stage2"]["initial_learning_rate"] == .00001
    selected = root / f"models/{summary['selected_stage']}_best.keras"
    best = root / "models/best_model.keras"
    assert sha256_file(selected) == sha256_file(best)
    first = tf.keras.models.load_model(selected, compile=False)
    restored = tf.keras.models.load_model(best, compile=False)
    np.testing.assert_allclose(first(images, training=False), restored(images, training=False), atol=1e-6)
    np.testing.assert_allclose(
        restored.get_layer("resnet50_preprocessing")(images),
        tf.keras.applications.resnet50.preprocess_input(tf.constant(images)), atol=1e-6,
    )
    assert summary["manifest_checksums"]["train.csv"] == "synthetic-train"
    assert summary["class_mapping"] == training.CLASS_MAPPING
    assert summary["training_class_counts"] == [1] * 6
    assert summary["batch_size"] == 2 and summary["seed"] == 42
    assert summary["parameters"] == 23850758
    config = next(layer for layer in restored.get_config()["layers"] if layer["name"] == "backbone")
    assert config["inbound_nodes"][0]["kwargs"]["training"] is False
    with (root / "models/history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    assert [row["stage"] for row in history] == ["stage1", "stage2"]
    assert [row["stage_epoch"] for row in history] == ["1", "1"]
    assert [row["epoch"] for row in history] == ["1", "2"]
    assert all(np.isfinite(float(row[key])) for row in history for key in ("loss", "accuracy", "val_loss", "val_accuracy"))
    assert json.loads((root / "models/training_summary.json").read_text())["selected_stage"] == summary["selected_stage"]
    for metric in ("accuracy", "loss"):
        assert (root / f"figures/resnet50_{metric}.png").read_bytes().startswith(b"\x89PNG")


def test_batch_normalization_and_early_backbone_weights_remain_unchanged(synthetic_run):
    root, _, _ = synthetic_run
    first = tf.keras.models.load_model(root / "models/stage1_best.keras", compile=False).get_layer("backbone")
    second = tf.keras.models.load_model(root / "models/stage2_best.keras", compile=False).get_layer("backbone")
    for index, (before, after) in enumerate(zip(first.layers, second.layers)):
        if isinstance(after, tf.keras.layers.BatchNormalization) or index < len(second.layers) - 30:
            # Keras reloads stateless InputLayer with trainable=True; it has no
            # trainable variables. BatchNormalization flags must stay frozen.
            assert not after.trainable_weights
            if isinstance(after, tf.keras.layers.BatchNormalization):
                assert not after.trainable
            for a, b in zip(before.get_weights(), after.get_weights()):
                np.testing.assert_array_equal(a, b)
    assert any(layer.trainable_weights for layer in second.layers[-30:])


def test_artifacts_are_not_overwritten(synthetic_run):
    root, _, _ = synthetic_run
    before = sha256_file(root / "models/best_model.keras")
    with pytest.raises(FileExistsError):
        training.train_resnet50(None, None, list(range(6)), output_dir=root / "models", figures_dir=root / "figures")
    assert before == sha256_file(root / "models/best_model.keras")


@pytest.mark.parametrize("target", ["resnet50", "cnn", "mobilenet", "figures", "download"])
def test_synthetic_runs_are_isolated_and_offline(tmp_path, target):
    output = tmp_path / "models"
    figures = tmp_path / "figures"
    if target == "resnet50":
        output = training.DEFAULT_OUTPUT_DIR
    elif target == "cnn":
        output = training.PROJECT_ROOT / "models/custom_cnn"
    elif target == "mobilenet":
        output = training.PROJECT_ROOT / "models/mobilenet_v2"
    elif target == "figures":
        figures = training.DEFAULT_FIGURES_DIR
    with pytest.raises(ValueError):
        training.train_resnet50(None, None, list(range(6)), output_dir=output, figures_dir=figures,
                                weights="imagenet" if target == "download" else None)


def test_stage_callbacks_are_independent(tmp_path):
    first = training.stage_callbacks(tmp_path / "stage1_best.keras")
    second = training.stage_callbacks(tmp_path / "stage2_best.keras")
    assert all(a is not b for a, b in zip(first, second))
    early, reduce, checkpoint = first
    assert early.patience == 3 and early.restore_best_weights
    assert reduce.patience == 2 and reduce.factor == .5
    assert early.monitor == reduce.monitor == checkpoint.monitor == "val_loss"
    assert checkpoint.save_best_only and checkpoint.filepath != second[-1].filepath


def test_cli_uses_only_training_and_validation(tmp_path, monkeypatch):
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    (processed / "class_mapping.json").write_text(json.dumps(training.CLASS_MAPPING))
    for split in ("train", "validation"):
        (processed / f"{split}.csv").write_text("class_index\n0\n1\n2\n3\n4\n5\n")
    calls = []

    def dataset(split, **kwargs):
        calls.append(split)
        assert kwargs == {"batch_size": 4, "seed": 42}
        return split

    def fit(train, validation, labels, **kwargs):
        assert (train, validation) == ("train", "validation") and labels == list(range(6))
        assert kwargs["weights"] == "imagenet" and kwargs["run_type"] == "full_training"
        assert kwargs["stage1_epochs"] == 2 and kwargs["stage2_epochs"] == 3
        assert kwargs["stage1_learning_rate"] == .002 and kwargs["stage2_learning_rate"] == .00002
        assert kwargs["fine_tune_layers"] == 20
        assert set(kwargs["manifest_checksums"]) == {"train.csv", "validation.csv", "class_mapping.json"}
        assert kwargs["figures_dir"] == tmp_path / "output/figures"
        return {"mocked": True}

    monkeypatch.setattr(training, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(training, "build_dataset", dataset)
    monkeypatch.setattr(training, "train_resnet50", fit)
    training.main(["--stage1-epochs", "2", "--stage2-epochs", "3", "--batch-size", "4",
                   "--stage1-learning-rate", ".002", "--stage2-learning-rate", ".00002",
                   "--fine-tune-layers", "20", "--output-dir", str(tmp_path / "output")])
    assert calls == ["train", "validation"]
