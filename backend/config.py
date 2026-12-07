"""Local backend configuration; paths may be overridden with environment variables."""

from dataclasses import dataclass, field
import os
from pathlib import Path

from src.data.download import PROJECT_ROOT


MODEL_IDS = ("custom_cnn", "mobilenet_v2", "resnet50")


@dataclass(frozen=True)
class Settings:
    model_dir: Path = field(default_factory=lambda: Path(os.getenv("ECOSORT_MODEL_DIR", str(PROJECT_ROOT / "models"))))
    evaluation_dir: Path = field(default_factory=lambda: Path(os.getenv("ECOSORT_EVALUATION_DIR", str(PROJECT_ROOT / "reports/evaluation_v2"))))
    class_mapping_path: Path = field(default_factory=lambda: Path(os.getenv("ECOSORT_CLASS_MAPPING", str(PROJECT_ROOT / "data/processed/class_mapping.json"))))
    inference_concurrency: int = field(default_factory=lambda: int(os.getenv("ECOSORT_INFERENCE_CONCURRENCY", "1")))

    def __post_init__(self):
        if self.inference_concurrency < 1:
            raise ValueError("Inference concurrency must be positive")


CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
