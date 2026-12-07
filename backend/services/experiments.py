"""Read-only experiment views bound to recorded evaluation provenance."""

import csv
import json
import math

from backend.config import MODEL_IDS
from src.data.download import sha256_file
from src.data.prepare import CLASS_MAPPING


def read_evaluation_summary(settings):
    """Use one configured run; never search other directories for missing models."""
    evaluation = json.loads((settings.evaluation_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    if (evaluation["status"] != "completed" or evaluation["class_mapping"] != CLASS_MAPPING
            or sha256_file(settings.class_mapping_path) != evaluation["manifest_checksums"]["class_mapping.json"]):
        raise ValueError("Invalid evaluation provenance")
    return evaluation


def load_experiments(settings, evaluation=None):
    models, errors = {}, {}
    try:
        evaluation = read_evaluation_summary(settings) if evaluation is None else evaluation
    except Exception:
        return {}, {name: "Experiment provenance unavailable or invalid." for name in MODEL_IDS}, {}
    for name in MODEL_IDS:
        try:
            directory = settings.model_dir / name
            provenance = evaluation["models"][name]
            summary_path, history_path = directory / "training_summary.json", directory / "history.csv"
            checkpoint = directory / "best_model.keras"
            if any(sha256_file(path) != provenance[key] for path, key in (
                (summary_path, "summary_sha256"), (history_path, "history_sha256"), (checkpoint, "model_sha256"),
            )):
                raise ValueError("Experiment artifact checksum mismatch")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if (summary["run_type"] != "full_training" or summary["seed"] != 42
                    or summary["class_mapping"] != CLASS_MAPPING
                    or any(summary["manifest_checksums"][key] != evaluation["manifest_checksums"][key]
                           for key in ("train.csv", "validation.csv", "class_mapping.json"))):
                raise ValueError("Invalid training provenance")
            batch_size = summary["batch_size"]
            if type(batch_size) is not int or batch_size < 1 or provenance.get("training_batch_size", batch_size) != batch_size:
                raise ValueError("Invalid training batch size")
            parameters = summary.get("model_parameters", summary.get("parameters"))
            if (parameters != provenance["parameters"] or checkpoint.stat().st_size != provenance["saved_file_bytes"]
                    or parameters <= 0 or summary["duration_seconds"] <= 0
                    or not math.isfinite(summary["duration_seconds"])
                    or not math.isclose(summary["duration_seconds"], provenance["training_duration_seconds"], abs_tol=1e-6)):
                raise ValueError("Inconsistent experiment metadata")
            with history_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            history = []
            stage_counts = {}
            for index, row in enumerate(rows, 1):
                stage = row.get("stage", "training")
                allowed = ("training",) if name == "custom_cnn" else ("stage1", "stage2")
                if stage not in allowed or int(row["epoch"]) != index:
                    raise ValueError("Invalid experiment epoch order")
                stage_counts[stage] = stage_counts.get(stage, 0) + 1
                point = {"epoch": index, "stage": stage, "stage_epoch": int(row.get("stage_epoch", index))}
                if point["stage_epoch"] != stage_counts[stage]:
                    raise ValueError("Invalid stage-local epoch order")
                for key in ("accuracy", "val_accuracy", "loss", "val_loss", "learning_rate"):
                    value = float(row[key])
                    if not math.isfinite(value) or value < 0 or ("accuracy" in key and value > 1):
                        raise ValueError("Invalid history value")
                    point[key] = value
                history.append(point)
            stages = []
            for stage in (("training",) if name == "custom_cnn" else ("stage1", "stage2")):
                points = [point for point in history if point["stage"] == stage]
                recorded = summary if stage == "training" else summary["stages"][stage]
                if not points or len(points) != recorded["epochs_completed"]:
                    raise ValueError("Missing experiment stage")
                best = min(points, key=lambda point: point["val_loss"])
                recorded_loss = recorded["best_epoch_validation_metrics"]["loss"] if stage == "training" else recorded["validation_loss"]
                recorded_accuracy = recorded["best_epoch_validation_metrics"]["accuracy"] if stage == "training" else recorded["validation_accuracy"]
                if (best["stage_epoch"] != recorded["best_epoch"]
                        or not math.isclose(best["val_loss"], recorded_loss, abs_tol=1e-6)
                        or not math.isclose(best["val_accuracy"], recorded_accuracy, abs_tol=1e-6)):
                    raise ValueError("History and summary disagree")
                stages.append({"stage": stage, "epochs_completed": len(points), "best_epoch": recorded["best_epoch"],
                               "trainable_parameters": recorded.get("trainable_parameters")})
            if name != "custom_cnn":
                if [point["stage"] for point in history] != ["stage1"] * stage_counts["stage1"] + ["stage2"] * stage_counts["stage2"]:
                    raise ValueError("Interleaved training stages")
                selected = min(("stage1", "stage2"), key=lambda stage: summary["stages"][stage]["validation_loss"])
                if summary["selected_stage"] != selected or provenance["selected_stage"] != selected:
                    raise ValueError("Invalid selected stage")
                architecture = "ResNet50" if name == "resnet50" else "MobileNetV2"
                if summary["pretrained_weight_source"] != f"tf.keras.applications.{architecture} ImageNet weights":
                    raise ValueError("Invalid pretrained weight source")
                selected_metrics = summary["validation_metrics"]
                if (summary["best_epoch"] != summary["stages"][selected]["best_epoch"]
                        or any(not math.isclose(selected_metrics[f"validation_{key}"], summary["stages"][selected][f"validation_{key}"], abs_tol=1e-6)
                               for key in ("loss", "accuracy"))):
                    raise ValueError("Invalid selected validation metrics")
                stage_hashes = provenance.get("stage_checkpoint_sha256", {})
                if name == "resnet50" and set(stage_hashes) != {"stage1", "stage2"}:
                    raise ValueError("Missing ResNet50 stage provenance")
                for stage, digest in stage_hashes.items():
                    if stage not in {"stage1", "stage2"} or sha256_file(directory / f"{stage}_best.keras") != digest:
                        raise ValueError("Stage checkpoint checksum mismatch")
                if stage_hashes and stage_hashes[selected] != provenance["model_sha256"]:
                    raise ValueError("Selected checkpoint mismatch")
            if name == "resnet50" and (
                summary.get("test_split_evaluated") is not False or summary.get("input_shape") != [224, 224, 3]
                or summary.get("normalization") != "ResNet50 RGB to BGR, ImageNet mean subtraction inside model"
                or summary.get("include_top") is not False or summary.get("dense_units") != 128 or summary.get("dropout") != .3
                or summary.get("batch_normalization") != "frozen; backbone called with training=False in both stages"
            ):
                raise ValueError("Invalid ResNet50 training configuration")
            selected_points = [point for point in history if point["stage"] == provenance["selected_stage"]]
            chosen = min(selected_points, key=lambda point: point["val_loss"])
            if (chosen["stage_epoch"] != provenance["best_epoch"]
                    or not math.isclose(chosen["val_loss"], provenance["validation_loss"], abs_tol=1e-6)
                    or not math.isclose(chosen["val_accuracy"], provenance["validation_accuracy"], abs_tol=1e-6)):
                raise ValueError("Selected experiment metrics mismatch")
            models[name] = {
                "model_id": name, "parameters": parameters, "checkpoint_size_bytes": checkpoint.stat().st_size,
                "training_duration_seconds": summary["duration_seconds"],
                "training_batch_size": batch_size,
                "training_samples": summary["training_samples"], "validation_samples": summary["validation_samples"],
                "selected_stage": provenance["selected_stage"], "best_epoch": provenance["best_epoch"],
                "validation_accuracy": provenance["validation_accuracy"], "validation_loss": provenance["validation_loss"],
                "fine_tuning_start_epoch": stage_counts["stage1"] + 1 if name != "custom_cnn" else None,
                "stages": stages, "history": history,
            }
        except Exception:
            errors[name] = "Experiment artifacts unavailable or inconsistent."
    # Explicit public benchmark fields only; no image paths or arbitrary metadata.
    benchmark = {key: evaluation.get("benchmark", {}).get(key) for key in
                 ("device", "batch_size", "warmup_iterations", "repeats", "timing", "processor", "logical_cpus")}
    return models, errors, benchmark
