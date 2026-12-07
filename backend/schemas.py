"""Public response schemas: only explicit fields can leave the service."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.data.prepare import CLASS_MAPPING


Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class PredictionResponse(BaseModel):
    model_id: Literal["custom_cnn", "mobilenet_v2", "resnet50"]
    predicted_class: str
    class_index: int = Field(ge=0, le=5)
    confidence: Probability
    probabilities: dict[str, Probability]
    sorting_recommendation: str
    disclaimer: str
    inference_duration_ms: Nonnegative


class ClassMetrics(BaseModel):
    precision: Probability
    recall: Probability
    f1_score: Probability = Field(alias="f1-score")
    support: Nonnegative


class LatencyMetrics(BaseModel):
    mean_ms: Nonnegative
    median_ms: Nonnegative
    p95_ms: Nonnegative


class EvaluationMetrics(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sample_count: int = Field(gt=0)
    accuracy: Probability
    macro_precision: Probability
    macro_recall: Probability
    macro_f1: Probability
    weighted_precision: Probability
    weighted_recall: Probability
    weighted_f1: Probability
    sparse_categorical_crossentropy: Nonnegative
    per_class: dict[str, ClassMetrics]
    confusion_matrix: list[list[int]]
    normalized_confusion_matrix: list[list[Probability]]
    latency: LatencyMetrics

    @model_validator(mode="after")
    def consistent_classes(self):
        if set(self.per_class) != set(CLASS_MAPPING):
            raise ValueError("Invalid metric classes")
        for matrix in (self.confusion_matrix, self.normalized_confusion_matrix):
            if len(matrix) != 6 or any(len(row) != 6 for row in matrix):
                raise ValueError("Invalid confusion matrix shape")
        if any(value < 0 for row in self.confusion_matrix for value in row):
            raise ValueError("Negative confusion matrix support")
        if sum(map(sum, self.confusion_matrix)) != self.sample_count:
            raise ValueError("Confusion matrix sample count mismatch")
        return self
