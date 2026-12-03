"""Lifespan-owned models, artifact metadata, and bounded inference execution."""

import json
import logging
from threading import BoundedSemaphore

import numpy as np
import tensorflow as tf

from backend.config import MODEL_IDS
from backend.schemas import EvaluationMetrics
from backend.services.experiments import load_experiments
from src.data.download import sha256_file
from src.data.prepare import CLASS_MAPPING
from src.inference.predict import predict_image


logger = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


class InferenceService:
    def __init__(self, settings, model_loader=None):
        self.settings = settings
        self.loader = model_loader or tf.keras.models.load_model
        self.models, self.model_errors, self.metrics, self.metric_errors = {}, {}, {}, {}
        self.mapping_ready = False
        self.experiments, self.experiment_errors, self.benchmark = {}, {}, {}
        self.slots = BoundedSemaphore(settings.inference_concurrency)

    def load(self):
        try:
            mapping = json.loads(self.settings.class_mapping_path.read_text(encoding="utf-8"))
            if mapping != CLASS_MAPPING:
                raise ValueError("Invalid class mapping")
            self.mapping_ready = True
        except Exception:
            self.model_errors = {name: "Class mapping unavailable or invalid." for name in MODEL_IDS}
        if self.mapping_ready:
            for name in MODEL_IDS:
                try:
                    path = self.settings.model_dir / name / "best_model.keras"
                    model = self.loader(path, compile=False)
                    if model.input_shape != (None, 224, 224, 3) or model.output_shape != (None, 6):
                        raise ValueError("Invalid model shape")
                    scale = model.get_layer("rescaling")
                    expected = (1 / 255, 0) if name == "custom_cnn" else (1 / 127.5, -1)
                    if not isinstance(scale, tf.keras.layers.Rescaling) or not np.allclose([scale.scale, scale.offset], expected):
                        raise ValueError("Invalid internal normalization")
                    self.models[name] = model
                except Exception:
                    self.model_errors[name] = "Checkpoint unavailable or invalid."
                    logger.warning("Could not initialize model %s", name)
        try:
            summary = json.loads((self.settings.evaluation_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
            if summary["status"] != "completed" or summary["class_mapping"] != CLASS_MAPPING:
                raise ValueError("Invalid evaluation summary")
            for name in MODEL_IDS:
                try:
                    raw = json.loads((self.settings.evaluation_dir / f"{name}_metrics.json").read_text(encoding="utf-8"))
                    parsed = EvaluationMetrics.model_validate(raw)
                    expected_hash = summary["models"][name]["model_sha256"]
                    if (raw["provenance"]["model_sha256"] != expected_hash
                            or raw["test_manifest_sha256"] != summary["manifest_checksums"]["test.csv"]
                            or parsed.sample_count != summary["sample_count"]):
                        raise ValueError("Evaluation provenance mismatch")
                    checkpoint = self.settings.model_dir / name / "best_model.keras"
                    if checkpoint.exists() and sha256_file(checkpoint) != expected_hash:
                        raise ValueError("Evaluation/checkpoint mismatch")
                    self.metrics[name] = parsed.model_dump(by_alias=True)
                except Exception:
                    self.metric_errors[name] = "Evaluation artifact unavailable or invalid."
        except Exception:
            self.metric_errors = {name: "Evaluation summary unavailable or invalid." for name in MODEL_IDS}
        self.experiments, self.experiment_errors, self.benchmark = load_experiments(self.settings)

    def health(self):
        inference_ready = len(self.models) == 2 and self.mapping_ready
        metrics_ready = len(self.metrics) == 2
        return {"status": "ok" if inference_ready and metrics_ready else "degraded",
                "ready": inference_ready and metrics_ready, "inference_ready": inference_ready,
                "metrics_ready": metrics_ready, "default_model": "mobilenet_v2",
                "models": self.model_list()}

    def model_list(self):
        return [{"model_id": name, "default": name == "mobilenet_v2", "available": name in self.models,
                 "metrics_available": name in self.metrics, "model_error": self.model_errors.get(name),
                 "metrics_error": self.metric_errors.get(name)} for name in MODEL_IDS]

    def predict(self, data, model_id):
        if model_id not in MODEL_IDS:
            raise ServiceError(400, "Unsupported model identifier.")
        if model_id not in self.models:
            raise ServiceError(503, "Requested model is unavailable.")
        if not self.slots.acquire(blocking=False):
            raise ServiceError(429, "Inference capacity is busy; retry shortly.")
        try:
            return {"model_id": model_id, **predict_image(self.models[model_id], data)}
        finally:
            self.slots.release()

    def close(self):
        self.models.clear()
        self.metrics.clear()
        self.experiments.clear()
