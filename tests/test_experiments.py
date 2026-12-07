"""Read-only experiment endpoint tests using synthetic metadata and artifacts."""

import csv
import json

from fastapi.testclient import TestClient
import pytest

from backend.config import MODEL_IDS, Settings
from backend.main import create_app
from backend.services.experiments import load_experiments
from src.data.download import sha256_file, write_json
from src.data.prepare import CLASS_MAPPING


@pytest.fixture
def experiment_settings(tmp_path):
    models, evaluation = tmp_path / "models", tmp_path / "evaluation"
    evaluation.mkdir()
    mapping = tmp_path / "mapping.json"
    write_json(mapping, CLASS_MAPPING)
    checksums = {"train.csv": "1" * 64, "validation.csv": "2" * 64, "class_mapping.json": sha256_file(mapping)}
    recorded = {"status": "completed", "class_mapping": CLASS_MAPPING, "manifest_checksums": checksums,
                "models": {}, "benchmark": {"device": "/CPU:0", "batch_size": 1, "warmup_iterations": 5,
                                              "repeats": 30, "input_path": "/private/do-not-expose"}}
    for name in MODEL_IDS:
        directory = models / name
        directory.mkdir(parents=True)
        checkpoint = directory / "best_model.keras"
        checkpoint.write_bytes(f"Synthetic: {name}".encode())
        summary = {"run_type": "full_training", "seed": 42, "class_mapping": CLASS_MAPPING,
                   "manifest_checksums": checksums, "training_samples": 6, "validation_samples": 6,
                   "duration_seconds": 5., "best_epoch": 2, "internal_path": "/private/secret",
                   "batch_size": 16 if name == "resnet50" else 32, "test_split_evaluated": False}
        history = []
        if name == "custom_cnn":
            summary.update({"model_parameters": 24, "epochs_completed": 2,
                            "best_epoch_validation_metrics": {"loss": .4, "accuracy": .7}})
            stages = [("training", .6, .4, .5, .7)]
            selected = "training"
        else:
            summary.update({"parameters": 24, "selected_stage": "stage2", "stages": {
                "stage1": {"epochs_completed": 2, "best_epoch": 2, "validation_loss": .4, "validation_accuracy": .7, "trainable_parameters": 6},
                "stage2": {"epochs_completed": 2, "best_epoch": 2, "validation_loss": .2, "validation_accuracy": .9, "trainable_parameters": 12},
            }})
            stages = [("stage1", .6, .4, .5, .7), ("stage2", .3, .2, .8, .9)]
            selected = "stage2"
            summary["pretrained_weight_source"] = f"tf.keras.applications.{'ResNet50' if name == 'resnet50' else 'MobileNetV2'} ImageNet weights"
            summary["validation_metrics"] = {"validation_loss": .2, "validation_accuracy": .9}
            if name == "resnet50":
                summary.update({"input_shape": [224, 224, 3], "include_top": False, "dense_units": 128, "dropout": .3,
                                "normalization": "ResNet50 RGB to BGR, ImageNet mean subtraction inside model",
                                "batch_normalization": "frozen; backbone called with training=False in both stages"})
                summary["stages"]["stage1"].update({"epochs_completed": 3, "best_epoch": 3})
        for stage, first_loss, last_loss, first_accuracy, last_accuracy in stages:
            points = [(first_loss, first_accuracy), (last_loss, last_accuracy)]
            if name == "resnet50" and stage == "stage1":
                points.insert(1, (.5, .6))
            for local, (loss, accuracy) in enumerate(points, 1):
                history.append({"epoch": len(history) + 1, "stage": stage, "stage_epoch": local,
                                "accuracy": accuracy, "val_accuracy": accuracy, "loss": loss,
                                "val_loss": loss, "learning_rate": .001})
        with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        write_json(directory / "training_summary.json", summary)
        best = history[-1]
        recorded["models"][name] = {"model_sha256": sha256_file(checkpoint),
                                    "summary_sha256": sha256_file(directory / "training_summary.json"),
                                    "history_sha256": sha256_file(directory / "history.csv"),
                                    "saved_file_bytes": checkpoint.stat().st_size, "parameters": 24,
                                    "training_duration_seconds": 5., "selected_stage": selected,
                                    "best_epoch": 2, "validation_loss": best["val_loss"], "validation_accuracy": best["val_accuracy"]}
        if name != "custom_cnn":
            for stage in ("stage1", "stage2"):
                (directory / f"{stage}_best.keras").write_bytes(checkpoint.read_bytes())
            recorded["models"][name]["stage_checkpoint_sha256"] = {stage: sha256_file(directory / f"{stage}_best.keras") for stage in ("stage1", "stage2")}
        recorded["models"][name]["training_batch_size"] = summary["batch_size"]
    write_json(evaluation / "evaluation_summary.json", recorded)
    return Settings(model_dir=models, evaluation_dir=evaluation, class_mapping_path=mapping)


class ExperimentService:
    def __init__(self, settings):
        self.settings = settings

    def load(self):
        self.experiments, self.experiment_errors, self.benchmark = load_experiments(self.settings)

    def close(self):
        pass


def test_experiments_expose_validated_public_fields_and_stages(experiment_settings):
    before = {str(path): sha256_file(path) for path in experiment_settings.model_dir.rglob("*") if path.is_file()}
    with TestClient(create_app(service=ExperimentService(experiment_settings))) as client:
        response = client.get("/api/experiments")
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "ok" and result["unavailable_models"] == []
    assert result["models"]["mobilenet_v2"]["fine_tuning_start_epoch"] == 3
    assert [point["stage"] for point in result["models"]["mobilenet_v2"]["history"]] == ["stage1", "stage1", "stage2", "stage2"]
    assert result["models"]["mobilenet_v2"]["stages"][1]["trainable_parameters"] == 12
    assert result["models"]["custom_cnn"]["fine_tuning_start_epoch"] is None
    assert result["models"]["custom_cnn"]["parameters"] == 24
    assert result["models"]["resnet50"]["fine_tuning_start_epoch"] == 4
    assert result["models"]["resnet50"]["training_batch_size"] == 16
    assert result["models"]["mobilenet_v2"]["training_batch_size"] == 32
    assert "private" not in response.text and "internal_path" not in response.text
    assert before == {path: sha256_file(path) for path in before}


@pytest.mark.parametrize("broken", ["missing", "checkpoint", "history", "semantic"])
def test_missing_or_inconsistent_experiment_degrades_one_model(experiment_settings, broken):
    directory = experiment_settings.model_dir / "mobilenet_v2"
    if broken == "missing":
        (directory / "history.csv").unlink()
    elif broken == "checkpoint":
        (directory / "best_model.keras").write_bytes(b"changed")
    elif broken == "history":
        (directory / "history.csv").write_text("invalid")
    else:
        path = directory / "training_summary.json"
        summary = json.loads(path.read_text())
        summary["stages"]["stage2"]["best_epoch"] = 1
        write_json(path, summary)
        provenance_path = experiment_settings.evaluation_dir / "evaluation_summary.json"
        provenance = json.loads(provenance_path.read_text())
        provenance["models"]["mobilenet_v2"]["summary_sha256"] = sha256_file(path)
        write_json(provenance_path, provenance)
    with TestClient(create_app(service=ExperimentService(experiment_settings))) as client:
        response = client.get("/api/experiments")
    assert response.status_code == 200 and response.json()["status"] == "degraded"
    assert response.json()["unavailable_models"] == ["mobilenet_v2"]
    assert set(response.json()["models"]) == {"custom_cnn", "resnet50"}
    assert str(directory) not in response.text


def test_missing_evaluation_provenance_returns_unavailable(experiment_settings):
    (experiment_settings.evaluation_dir / "evaluation_summary.json").unlink()
    with TestClient(create_app(service=ExperimentService(experiment_settings))) as client:
        response = client.get("/api/experiments")
    assert response.status_code == 503 and response.json()["status"] == "unavailable"
    assert response.json()["models"] == {}


@pytest.mark.parametrize("broken", ["stage_checkpoint", "weight_source", "normalization", "batch_size", "stage_order"])
def test_invalid_resnet50_provenance_only_degrades_resnet50(experiment_settings, broken):
    directory = experiment_settings.model_dir / "resnet50"
    summary_path = directory / "training_summary.json"
    summary = json.loads(summary_path.read_text())
    if broken == "stage_checkpoint":
        (directory / "stage1_best.keras").write_bytes(b"changed")
    elif broken == "weight_source":
        summary["pretrained_weight_source"] = "unverified"
    elif broken == "normalization":
        summary["normalization"] = "Rescaling(1/255)"
    elif broken == "batch_size":
        summary["batch_size"] = 32
    else:
        with (directory / "history.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["stage"] = "stage2"
        with (directory / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(summary_path, summary)
    path = experiment_settings.evaluation_dir / "evaluation_summary.json"
    evaluation = json.loads(path.read_text())
    evaluation["models"]["resnet50"].update({"summary_sha256": sha256_file(summary_path),
                                            "history_sha256": sha256_file(directory / "history.csv")})
    write_json(path, evaluation)
    models, errors, _ = load_experiments(experiment_settings)
    assert set(models) == {"custom_cnn", "mobilenet_v2"} and list(errors) == ["resnet50"]


def test_legacy_experiments_are_explicitly_degraded_without_cross_directory_fallback(experiment_settings):
    path = experiment_settings.evaluation_dir / "evaluation_summary.json"
    evaluation = json.loads(path.read_text())
    del evaluation["models"]["resnet50"]
    write_json(path, evaluation)
    with TestClient(create_app(service=ExperimentService(experiment_settings))) as client:
        result = client.get("/api/experiments").json()
    assert result["status"] == "degraded" and result["unavailable_models"] == ["resnet50"]
    assert set(result["models"]) == {"custom_cnn", "mobilenet_v2"}
