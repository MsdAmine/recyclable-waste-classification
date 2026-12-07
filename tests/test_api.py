"""HTTP tests inject lightweight models and temporary synthetic artifacts."""

import csv
import json
import io
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from backend.config import MODEL_IDS, Settings
from backend.main import create_app
from backend.schemas import PredictionResponse
from backend.services.inference import InferenceService
from src.data.download import sha256_file, write_json
from src.data.prepare import CLASS_MAPPING
from src.evaluation.utils import calculate_metrics


def upload_bytes(image_format="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", (16, 12), (20, 80, 160)).save(stream, format=image_format)
    return stream.getvalue()


class SyntheticModel:
    input_shape = (None, 224, 224, 3)
    output_shape = (None, 6)

    def __init__(self, name):
        self.name = name
        self.calls = []
        self.output = None

    def get_layer(self, name):
        if self.name == "resnet50":
            from src.models.resnet50 import ResNet50Preprocessing
            assert name == "resnet50_preprocessing"
            return ResNet50Preprocessing()
        assert name == "rescaling"
        return tf.keras.layers.Rescaling(1 / 255 if self.name == "custom_cnn" else 1 / 127.5,
                                        offset=0 if self.name == "custom_cnn" else -1)

    def __call__(self, batch, training=False):
        assert training is False
        assert batch.shape == (1, 224, 224, 3)
        assert float(tf.reduce_max(batch)) > 1
        self.calls.append(threading.get_ident())
        if self.output is not None:
            return self.output
        values = np.full((1, 6), .02, dtype=np.float32)
        values[0, 0 if self.name == "custom_cnn" else 4] = .9
        return tf.constant(values)


@pytest.fixture
def configured_service(tmp_path):
    mapping = tmp_path / "mapping.json"
    write_json(mapping, CLASS_MAPPING)
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    models = tmp_path / "models"
    summary = {"status": "completed", "class_mapping": CLASS_MAPPING, "sample_count": 6,
               "manifest_checksums": {"test.csv": "f" * 64, "class_mapping.json": sha256_file(mapping),
                                      "train.csv": "1" * 64, "validation.csv": "2" * 64}, "models": {}}
    comparison = []
    for name in MODEL_IDS:
        path = models / name / "best_model.keras"
        path.parent.mkdir(parents=True)
        path.write_bytes(f"Synthetic checkpoint: {name}".encode())
        checksum = sha256_file(path)
        metrics = calculate_metrics(np.arange(6), np.eye(6))
        provenance = {"model_sha256": checksum}
        training = {"run_type": "full_training", "seed": 42, "test_split_evaluated": False,
                    "class_mapping": CLASS_MAPPING, "manifest_checksums": summary["manifest_checksums"],
                    "training_samples": 6, "validation_samples": 6, "batch_size": 16 if name == "resnet50" else 32,
                    "duration_seconds": 1., "parameters": 24, "best_epoch": 1, "selected_stage": "stage2",
                    "input_shape": [224, 224, 3], "include_top": False, "dense_units": 128, "dropout": .3,
                    "normalization": "ResNet50 RGB to BGR, ImageNet mean subtraction inside model",
                    "batch_normalization": "frozen; backbone called with training=False in both stages",
                    "pretrained_weight_source": f"tf.keras.applications.{'ResNet50' if name == 'resnet50' else 'MobileNetV2'} ImageNet weights",
                    "validation_metrics": {"validation_loss": .2, "validation_accuracy": .9},
                    "stages": {stage: {"epochs_completed": 1, "best_epoch": 1, "validation_loss": loss,
                                       "validation_accuracy": accuracy} for stage, loss, accuracy in (("stage1", .4, .7), ("stage2", .2, .9))}}
        rows = [{"epoch": index, "stage": stage, "stage_epoch": 1, "loss": loss, "val_loss": loss,
                 "accuracy": accuracy, "val_accuracy": accuracy, "learning_rate": .001}
                for index, (stage, loss, accuracy) in enumerate((("stage1", .4, .7), ("stage2", .2, .9)), 1)]
        if name == "custom_cnn":
            training.update({"epochs_completed": 1, "best_epoch_validation_metrics": {"loss": .2, "accuracy": .9}})
            rows = [{"epoch": 1, "stage": "training", "stage_epoch": 1, "loss": .2, "val_loss": .2,
                     "accuracy": .9, "val_accuracy": .9, "learning_rate": .001}]
        with (path.parent / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write_json(path.parent / "training_summary.json", training)
        for stage in ("stage1", "stage2"):
            (path.parent / f"{stage}_best.keras").write_bytes(path.read_bytes())
        provenance.update({"summary_sha256": sha256_file(path.parent / "training_summary.json"),
                           "history_sha256": sha256_file(path.parent / "history.csv"), "parameters": 24,
                           "saved_file_bytes": path.stat().st_size, "training_duration_seconds": 1.,
                           "validation_loss": .2, "validation_accuracy": .9, "best_epoch": 1,
                           "selected_stage": "training" if name == "custom_cnn" else "stage2", "training_batch_size": training["batch_size"],
                           "stage_checkpoint_sha256": {"stage1": checksum, "stage2": checksum}})
        metrics.update({"latency": {"mean_ms": 1, "median_ms": 1, "p95_ms": 2},
                        "provenance": provenance, "test_manifest_sha256": "f" * 64,
                        "internal_path": "C:/private/should-not-be-returned"})
        write_json(evaluation / f"{name}_metrics.json", metrics)
        summary["models"][name] = provenance
        comparison.append({"model": name, "model_sha256": checksum,
                           **{key: metrics[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                              "weighted_precision", "weighted_recall", "weighted_f1", "sparse_categorical_crossentropy")},
                           "latency_mean_ms": 1, "latency_median_ms": 1, "latency_p95_ms": 2})
    with (evaluation / "model_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(comparison[0])); writer.writeheader(); writer.writerows(comparison)
    write_json(evaluation / "evaluation_summary.json", summary)
    calls = []

    def loader(path, compile):
        assert compile is False
        if Path(path).parent.name == "resnet50":
            assert tf.keras.utils.get_registered_object("EcoSort>ResNet50Preprocessing") is not None
        calls.append(str(path))
        if not Path(path).exists():
            raise FileNotFoundError("C:/private/checkpoint.keras")
        return SyntheticModel(Path(path).parent.name)

    settings = Settings(model_dir=models, evaluation_dir=evaluation, class_mapping_path=mapping)
    return InferenceService(settings, model_loader=loader), calls


@pytest.fixture
def client(configured_service):
    service, _ = configured_service
    with TestClient(create_app(service=service)) as connection:
        yield connection


def test_health_models_classes_and_load_once(client, configured_service):
    service, calls = configured_service
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json()["ready"]
    assert len(calls) == 3
    models = client.get("/api/models").json()
    assert models["default_model"] == "mobilenet_v2"
    assert all(model["available"] for model in models["models"])
    classes = client.get("/api/classes").json()
    assert [row["class_name"] for row in classes["classes"]] == list(CLASS_MAPPING)
    assert all(row["sorting_recommendation"] for row in classes["classes"])
    for _ in range(2):
        assert client.post("/api/predict", files={"image": ("image.png", upload_bytes(), "image/png")}).status_code == 200
    service.load()
    assert len(calls) == 3 and len(service.models["mobilenet_v2"].calls) == 2


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_upload_default_selection_and_schema(client, image_format):
    # Valid bytes are authoritative, even with an untrusted name/MIME type.
    response = client.post("/api/predict", files={"image": ("untrusted.bin", upload_bytes(image_format), "application/octet-stream")})
    assert response.status_code == 200
    result = PredictionResponse.model_validate(response.json())
    assert result.model_id == "mobilenet_v2" and result.predicted_class == "plastic"
    assert result.class_index == 4 and result.confidence == pytest.approx(.9)
    assert set(result.probabilities) == set(CLASS_MAPPING)
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert result.inference_duration_ms > 0
    assert "do not guarantee recyclability" in result.disclaimer


def test_explicit_model_selection(client):
    response = client.post("/api/predict", data={"model_id": "custom_cnn"}, files={"image": ("image.png", upload_bytes())})
    assert response.status_code == 200 and response.json()["predicted_class"] == "cardboard"
    invalid = client.post("/api/predict", data={"model_id": "unknown"}, files={"image": ("image.png", upload_bytes())})
    assert invalid.status_code == 400


@pytest.mark.parametrize("payload,status", [(b"", 400), (b"invalid jpeg", 400), (upload_bytes("BMP"), 415),
                                            (b"a" * (5 * 1024**2 + 1), 413), (b"a" * (6 * 1024**2), 413)],
                         ids=["empty", "malformed", "unsupported", "file-too-large", "request-too-large"])
def test_invalid_and_oversized_uploads(client, payload, status):
    response = client.post("/api/predict", files={"image": ("image.jpg", payload, "image/jpeg")})
    assert response.status_code == status
    assert "Traceback" not in response.text and "C:/" not in response.text


def test_oversized_decoded_image(client):
    stream = io.BytesIO()
    Image.new("L", (5000, 4001)).save(stream, format="PNG")
    assert client.post("/api/predict", files={"image": ("image.png", stream.getvalue())}).status_code == 413


def test_multipart_validation_and_memory_only_uploads(client, monkeypatch):
    import tempfile

    def no_disk(*args, **kwargs):
        pytest.fail("Uploads must never roll onto disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", no_disk)
    # Valid JPEG followed by ignored trailing padding exceeds the default 1 MiB spool threshold.
    padded = upload_bytes("JPEG") + bytes(2 * 1024**2)
    assert client.post("/api/predict", files={"image": ("image.jpg", padded)}).status_code == 200
    assert client.post("/api/predict", json={"image": "wrong"}).status_code == 415
    assert client.post("/api/predict", files={"other": ("image.png", upload_bytes())}).status_code == 422
    malformed = client.post("/api/predict", content=b"broken", headers={"content-type": "multipart/form-data"})
    assert malformed.status_code == 400


def test_probability_validation_and_capacity(client, configured_service):
    service, _ = configured_service
    service.models["mobilenet_v2"].output = tf.constant([[float("nan")] * 6])
    assert client.post("/api/predict", files={"image": ("image.png", upload_bytes())}).status_code == 503
    service.models["mobilenet_v2"].output = None
    assert service.slots.acquire(blocking=False)
    try:
        response = client.post("/api/predict", files={"image": ("image.png", upload_bytes())})
        assert response.status_code == 429 and response.headers["retry-after"] == "1"
        assert client.post("/api/predict", data={"model_id": "resnet50"}, files={"image": ("image.png", upload_bytes())}).status_code == 429
    finally:
        service.slots.release()


def test_metrics_are_loaded_from_artifacts_and_sanitized(client):
    response = client.get("/api/metrics")
    assert response.status_code == 200 and response.json()["status"] == "ok"
    assert "internal_path" not in response.text and "private" not in response.text
    metrics = client.get("/api/metrics/mobilenet_v2").json()["metrics"]
    assert metrics["sample_count"] == 6 and metrics["accuracy"] == 1
    assert client.get("/api/metrics/unknown").status_code == 404


def test_missing_checkpoint_keeps_service_degraded_without_fallback(configured_service):
    service, _ = configured_service
    (service.settings.model_dir / "mobilenet_v2/best_model.keras").unlink()
    with TestClient(create_app(service=service)) as client:
        response = client.get("/api/health")
        assert response.status_code == 503 and not response.json()["inference_ready"]
        assert "private" not in response.text
        prediction = client.post("/api/predict", files={"image": ("image.png", upload_bytes())})
        assert prediction.status_code == 503
        assert client.post("/api/predict", data={"model_id": "custom_cnn"}, files={"image": ("image.png", upload_bytes())}).status_code == 200


@pytest.mark.parametrize("artifact", ["evaluation_summary.json", "mobilenet_v2_metrics.json"])
def test_missing_evaluation_artifacts(configured_service, artifact):
    service, _ = configured_service
    (service.settings.evaluation_dir / artifact).unlink()
    with TestClient(create_app(service=service)) as client:
        assert client.get("/api/health").status_code == 503
        assert client.get("/api/metrics/mobilenet_v2").status_code == 503
        aggregate = client.get("/api/metrics")
        assert aggregate.status_code == (503 if artifact == "evaluation_summary.json" else 200)
        assert client.post("/api/predict", files={"image": ("image.png", upload_bytes())}).status_code == 200


def test_invalid_mapping_and_stale_metrics(configured_service):
    service, _ = configured_service
    write_json(service.settings.class_mapping_path, {"wrong": 0})
    path = service.settings.evaluation_dir / "mobilenet_v2_metrics.json"
    metrics = json.loads(path.read_text())
    metrics["provenance"]["model_sha256"] = "0" * 64
    write_json(path, metrics)
    with TestClient(create_app(service=service)) as client:
        assert client.get("/api/health").status_code == 503
        assert client.get("/api/classes").status_code == 503
        assert client.get("/api/metrics/mobilenet_v2").status_code == 503


def test_swagger_and_local_cors(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "multipart/form-data" in schema["paths"]["/api/predict"]["post"]["requestBody"]["content"]
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        response = client.options("/api/predict", headers={"origin": origin, "access-control-request-method": "POST"})
        assert response.headers["access-control-allow-origin"] == origin
    response = client.options("/api/predict", headers={"origin": "https://untrusted.example", "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in response.headers


def test_inference_runs_off_the_event_loop(client, configured_service):
    from backend.routes.api import get_service
    service, _ = configured_service
    loop_threads = []

    async def dependency():
        loop_threads.append(threading.get_ident())
        return service

    client.app.dependency_overrides[get_service] = dependency
    response = client.post("/api/predict", files={"image": ("image.png", upload_bytes())})
    assert response.status_code == 200
    assert service.models["mobilenet_v2"].calls[-1] != loop_threads[-1]


def test_unexpected_errors_do_not_expose_paths(configured_service):
    service, _ = configured_service

    class BrokenModel(SyntheticModel):
        def __call__(self, batch, training=False):
            raise RuntimeError("C:/private/internal-model.keras")

    with TestClient(create_app(service=service), raise_server_exceptions=False) as client:
        service.models["mobilenet_v2"] = BrokenModel("mobilenet_v2")
        response = client.post("/api/predict", files={"image": ("image.png", upload_bytes())})
        assert response.status_code == 500
        assert "private" not in response.text and "Traceback" not in response.text


def test_resnet50_prediction_and_three_model_contracts(client):
    models = client.get("/api/models").json()
    assert [model["model_id"] for model in models["models"]] == list(MODEL_IDS)
    assert client.get("/api/health").json()["evaluation_mode"] == "three_model"
    response = client.post("/api/predict", data={"model_id": "resnet50"}, files={"image": ("item.png", upload_bytes())})
    result = PredictionResponse.model_validate(response.json())
    assert response.status_code == 200 and result.model_id == "resnet50"
    assert result.class_index == 4 and result.confidence == pytest.approx(.9)
    assert client.get("/api/metrics/resnet50").status_code == 200
    assert set(client.get("/api/metrics").json()["models"]) == set(MODEL_IDS)
    experiment = client.get("/api/experiments").json()["models"]["resnet50"]
    assert experiment["training_batch_size"] == 16 and experiment["fine_tuning_start_epoch"] == 2


@pytest.mark.parametrize("problem", ["missing", "invalid", "history"])
def test_resnet50_partial_availability(configured_service, problem):
    service, _ = configured_service
    if problem == "missing":
        (service.settings.model_dir / "resnet50/best_model.keras").unlink()
    elif problem == "history":
        (service.settings.model_dir / "resnet50/history.csv").unlink()
    else:
        original = service.loader

        def loader(path, compile):
            model = original(path, compile=compile)
            if Path(path).parent.name == "resnet50":
                model.get_layer = lambda name: tf.keras.layers.Rescaling(1 / 255)
            return model

        service.loader = loader
    with TestClient(create_app(service=service)) as client:
        assert client.get("/api/health").status_code == 503
        models = {row["model_id"]: row for row in client.get("/api/models").json()["models"]}
        assert models["resnet50"]["available"] is (problem == "history")
        if problem == "history":
            assert not models["resnet50"]["metrics_available"]
        response = client.post("/api/predict", data={"model_id": "resnet50"}, files={"image": ("item.png", upload_bytes())})
        assert response.status_code == (200 if problem == "history" else 503)
        assert client.post("/api/predict", files={"image": ("item.png", upload_bytes())}).json()["model_id"] == "mobilenet_v2"


def test_legacy_configuration_is_explicit_and_never_imports_other_run(configured_service):
    service, _ = configured_service
    path = service.settings.evaluation_dir / "evaluation_summary.json"
    summary = json.loads(path.read_text())
    del summary["models"]["resnet50"]
    write_json(path, summary)
    # A stray ResNet50 metrics file still exists; it must not be used.
    with TestClient(create_app(service=service)) as client:
        health = client.get("/api/health").json()
        assert health["evaluation_mode"] == "legacy_two_model" and "Legacy" in health["evaluation_warning"]
        result = client.get("/api/metrics").json()
        assert result["status"] == "degraded" and result["unavailable_models"] == ["resnet50"]
        assert client.get("/api/metrics/resnet50").status_code == 503
        assert client.get("/api/experiments").json()["unavailable_models"] == ["resnet50"]


def test_metrics_from_another_benchmark_run_are_rejected(configured_service):
    service, _ = configured_service
    path = service.settings.evaluation_dir / "custom_cnn_metrics.json"
    metrics = json.loads(path.read_text())
    metrics["latency"]["mean_ms"] = 100
    write_json(path, metrics)
    with TestClient(create_app(service=service)) as client:
        assert client.get("/api/metrics/custom_cnn").status_code == 503
        assert client.get("/api/metrics/resnet50").status_code == 200
        assert client.get("/api/metrics").json()["unavailable_models"] == ["custom_cnn"]


def test_serialized_resnet50_preprocessing_is_loaded_without_compilation(configured_service):
    from src.models.resnet50 import ResNet50Preprocessing

    service, _ = configured_service
    path = service.settings.model_dir / "resnet50/best_model.keras"
    model = tf.keras.Sequential([tf.keras.Input((224, 224, 3)), ResNet50Preprocessing(name="resnet50_preprocessing"),
                                 tf.keras.layers.GlobalAveragePooling2D(),
                                 tf.keras.layers.Dense(6, activation="softmax", kernel_initializer="zeros")])
    model.save(path)
    original = service.loader
    service.loader = lambda path, compile: tf.keras.models.load_model(path, compile=compile) if Path(path).parent.name == "resnet50" else original(path, compile=compile)
    with TestClient(create_app(service=service)) as client:
        assert not service.models["resnet50"].compiled
        response = client.post("/api/predict", data={"model_id": "resnet50"}, files={"image": ("item.png", upload_bytes())})
        assert response.status_code == 200 and response.json()["confidence"] == pytest.approx(1 / 6)


def test_default_evaluation_directory_and_environment_override(monkeypatch, tmp_path):
    monkeypatch.delenv("ECOSORT_EVALUATION_DIR", raising=False)
    assert Settings().evaluation_dir.name == "evaluation_v2"
    monkeypatch.setenv("ECOSORT_EVALUATION_DIR", str(tmp_path))
    assert Settings().evaluation_dir == tmp_path


def test_missing_cnn_history_is_reported_without_hiding_other_histories(configured_service):
    service, _ = configured_service
    (service.settings.model_dir / "custom_cnn/history.csv").unlink()
    with TestClient(create_app(service=service)) as client:
        health = client.get("/api/health")
        assert health.status_code == 503 and not health.json()["experiments_ready"]
        assert client.get("/api/experiments").json()["unavailable_models"] == ["custom_cnn"]
        assert client.get("/api/metrics/resnet50").status_code == 200
