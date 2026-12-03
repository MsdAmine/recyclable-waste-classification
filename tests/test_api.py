"""HTTP tests inject lightweight models and temporary synthetic artifacts."""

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
               "manifest_checksums": {"test.csv": "f" * 64}, "models": {}}
    for name in MODEL_IDS:
        path = models / name / "best_model.keras"
        path.parent.mkdir(parents=True)
        path.write_bytes(f"Synthetic checkpoint: {name}".encode())
        checksum = sha256_file(path)
        metrics = calculate_metrics(np.arange(6), np.eye(6))
        metrics.update({"latency": {"mean_ms": 1, "median_ms": 1, "p95_ms": 2},
                        "provenance": {"model_sha256": checksum}, "test_manifest_sha256": "f" * 64,
                        "internal_path": "C:/private/should-not-be-returned"})
        write_json(evaluation / f"{name}_metrics.json", metrics)
        summary["models"][name] = {"model_sha256": checksum}
    write_json(evaluation / "evaluation_summary.json", summary)
    calls = []

    def loader(path, compile):
        assert compile is False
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
    assert len(calls) == 2
    models = client.get("/api/models").json()
    assert models["default_model"] == "mobilenet_v2"
    assert all(model["available"] for model in models["models"])
    classes = client.get("/api/classes").json()
    assert [row["class_name"] for row in classes["classes"]] == list(CLASS_MAPPING)
    assert all(row["sorting_recommendation"] for row in classes["classes"])
    for _ in range(2):
        assert client.post("/api/predict", files={"image": ("image.png", upload_bytes(), "image/png")}).status_code == 200
    assert len(calls) == 2 and len(service.models["mobilenet_v2"].calls) == 2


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
