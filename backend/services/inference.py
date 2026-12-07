"""Lifespan-owned models, artifact metadata, and bounded inference execution."""

import csv
import json
import logging
from threading import BoundedSemaphore

import numpy as np
import tensorflow as tf

from backend.config import MODEL_IDS
from backend.schemas import EvaluationMetrics
from backend.services.experiments import load_experiments, read_evaluation_summary
from src.data.download import sha256_file
from src.data.prepare import CLASS_MAPPING
from src.inference.predict import predict_image
from src.models.resnet50 import ResNet50Preprocessing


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
        self.evaluation_mode = "unavailable"
        self.loaded = False
        self.slots = BoundedSemaphore(settings.inference_concurrency)

    def load(self):
        if self.loaded:
            return
        self.loaded = True
        self.models, self.model_errors, self.metrics, self.metric_errors = {}, {}, {}, {}
        self.experiments, self.experiment_errors, self.benchmark = {}, {}, {}
        self.mapping_ready = False
        self.evaluation_mode = "unavailable"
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
                    if name == "resnet50":
                        layer = model.get_layer("resnet50_preprocessing")
                        probe = tf.constant([[[[0., 127.5, 255.]]]])
                        if not isinstance(layer, ResNet50Preprocessing) or not np.allclose(
                            layer(probe), tf.keras.applications.resnet50.preprocess_input(probe), atol=1e-6, rtol=0,
                        ):
                            raise ValueError("Invalid internal preprocessing")
                    else:
                        scale = model.get_layer("rescaling")
                        expected = (1 / 255, 0) if name == "custom_cnn" else (1 / 127.5, -1)
                        if not isinstance(scale, tf.keras.layers.Rescaling) or not np.allclose([scale.scale, scale.offset], expected):
                            raise ValueError("Invalid internal normalization")
                    self.models[name] = model
                except Exception:
                    self.model_errors[name] = "Checkpoint unavailable or invalid."
                    logger.warning("Could not initialize model %s", name)
        try:
            summary = read_evaluation_summary(self.settings)
            declared = set(summary["models"])
            self.evaluation_mode = ("three_model" if declared == set(MODEL_IDS) else
                                    "legacy_two_model" if declared == {"custom_cnn", "mobilenet_v2"} else "partial")
            self.experiments, self.experiment_errors, self.benchmark = load_experiments(self.settings, summary)
            with (self.settings.evaluation_dir / "model_comparison.csv").open(newline="", encoding="utf-8") as stream:
                comparison = list(csv.DictReader(stream))
            for name in MODEL_IDS:
                try:
                    raw = json.loads((self.settings.evaluation_dir / f"{name}_metrics.json").read_text(encoding="utf-8"))
                    parsed = EvaluationMetrics.model_validate(raw)
                    expected_hash = summary["models"][name]["model_sha256"]
                    if (raw["provenance"] != summary["models"][name]
                            or raw["test_manifest_sha256"] != summary["manifest_checksums"]["test.csv"]
                            or parsed.sample_count != summary["sample_count"]):
                        raise ValueError("Evaluation provenance mismatch")
                    matches = [row for row in comparison if row["model"] == name]
                    if len(matches) != 1 or matches[0]["model_sha256"] != expected_hash:
                        raise ValueError("Evaluation comparison mismatch")
                    row = matches[0]
                    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision",
                                "weighted_recall", "weighted_f1", "sparse_categorical_crossentropy"):
                        if not np.isclose(float(row[key]), getattr(parsed, key), atol=1e-9, rtol=0):
                            raise ValueError("Evaluation metrics belong to another run")
                    for key in ("mean_ms", "median_ms", "p95_ms"):
                        if not np.isclose(float(row[f"latency_{key}"]), getattr(parsed.latency, key), atol=1e-9, rtol=0):
                            raise ValueError("Evaluation benchmark belongs to another run")
                    if name == "resnet50" and name not in self.experiments:
                        raise ValueError("ResNet50 training provenance unavailable or invalid")
                    checkpoint = self.settings.model_dir / name / "best_model.keras"
                    if checkpoint.exists() and sha256_file(checkpoint) != expected_hash:
                        raise ValueError("Evaluation/checkpoint mismatch")
                    self.metrics[name] = parsed.model_dump(by_alias=True)
                except Exception:
                    self.metric_errors[name] = "Evaluation artifact unavailable or invalid."
        except Exception:
            self.metric_errors = {name: "Evaluation summary unavailable or invalid." for name in MODEL_IDS}
        if not self.experiments and not self.experiment_errors:
            self.experiment_errors = {name: "Experiment provenance unavailable or invalid." for name in MODEL_IDS}

    def health(self):
        inference_ready = len(self.models) == len(MODEL_IDS) and self.mapping_ready
        metrics_ready = len(self.metrics) == len(MODEL_IDS)
        experiments_ready = len(self.experiments) == len(MODEL_IDS)
        ready = inference_ready and metrics_ready and experiments_ready
        return {"status": "ok" if ready else "degraded",
                "ready": ready, "inference_ready": inference_ready,
                "metrics_ready": metrics_ready, "default_model": "mobilenet_v2",
                "experiments_ready": experiments_ready, "evaluation_mode": self.evaluation_mode,
                "evaluation_warning": ("Legacy two-model evaluation configured; ResNet50 results are unavailable."
                                       if self.evaluation_mode == "legacy_two_model" else None),
                "models": self.model_list()}

    def model_list(self):
        return [{"model_id": name, "default": name == "mobilenet_v2", "available": name in self.models,
                 "metrics_available": name in self.metrics, "model_error": self.model_errors.get(name),
                 "experiments_available": name in self.experiments, "experiment_error": self.experiment_errors.get(name),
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
        self.loaded = False
