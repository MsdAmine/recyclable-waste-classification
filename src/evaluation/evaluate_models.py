"""Validate provenance and compare frozen checkpoints on the held-out manifest."""

import argparse
import csv
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform

import numpy as np
import sklearn
import tensorflow as tf

from src.data.download import PROJECT_ROOT, sha256_file, write_json
from src.data.pipeline import build_dataset
from src.data.prepare import CLASS_MAPPING
from src.evaluation.utils import (
    benchmark_cpu, calculate_metrics, collect_predictions, prediction_records,
    save_comparison_figures, save_model_figures,
    save_training_figures,
)


MODEL_NAMES = ("custom_cnn", "mobilenet_v2")
MODEL_CONFIGS = {
    "custom_cnn": {"rescaling": (1 / 255, 0)},
    "mobilenet_v2": {"rescaling": (1 / 127.5, -1),
                     "weight_source": "tf.keras.applications.MobileNetV2 ImageNet weights"},
    "resnet50": {"module": "src.models.resnet50",
                 "weight_source": "tf.keras.applications.ResNet50 ImageNet weights"},
}


def resolve_model_names(model_names=None):
    names = tuple(MODEL_NAMES if model_names is None else model_names)
    if not names or len(set(names)) != len(names) or any(name not in MODEL_CONFIGS for name in names):
        raise ValueError("Select distinct supported model identifiers")
    return names


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_provenance(root=PROJECT_ROOT, expected_test_samples=379, model_names=None):
    """Read metadata and hashes only: no model inference or test-image access."""
    root = Path(root)
    model_names = resolve_model_names(model_names)
    processed = root / "data/processed"
    mapping = json.loads((processed / "class_mapping.json").read_text(encoding="utf-8"))
    if mapping != CLASS_MAPPING:
        raise ValueError("Class mapping must match the six alphabetical classes")
    manifests = {split: read_csv(processed / f"{split}.csv") for split in ("train", "validation", "test")}
    if len(manifests["test"]) != expected_test_samples:
        raise ValueError(f"Expected {expected_test_samples} test images")
    seen = {key: set() for key in ("path", "sha256", "pixel_sha256")}
    for split, rows in manifests.items():
        if not rows or {row["class_name"] for row in rows} != set(mapping):
            raise ValueError(f"Missing classes in {split} manifest")
        for row in rows:
            path = Path(row["path"])
            if (path.is_absolute() or ".." in path.parts or "\\" in row["path"] or ":" in row["path"]
                    or len(path.parts) != 2 or path.parts[0] != row["class_name"]
                    or mapping[row["class_name"]] != int(row["class_index"])):
                raise ValueError("Invalid manifest path or class ordering")
            if any(len(row[key]) != 64 or any(char not in "0123456789abcdef" for char in row[key]) for key in ("sha256", "pixel_sha256")):
                raise ValueError("Invalid manifest image checksum")
        if len({row["path"] for row in rows}) != len(rows):
            raise ValueError(f"Repeated paths in {split}")
        for key in seen:
            current = {row[key] for row in rows}
            if seen[key] & current:
                raise ValueError("Cross-split image overlap or duplicate detected")
            seen[key].update(current)
    checksums = {name: sha256_file(processed / name) for name in ("train.csv", "validation.csv", "test.csv", "class_mapping.json")}
    provenance = {}
    for name in model_names:
        directory = root / "models" / name
        checkpoint = directory / "best_model.keras"
        summary_path = directory / "training_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary.get("run_type") != "full_training" or summary.get("seed") != 42
                or summary.get("test_split_evaluated") is not False or summary.get("class_mapping") != mapping):
            raise ValueError(f"Invalid training provenance for {name}")
        if any(summary.get("manifest_checksums", {}).get(key) != checksums[key] for key in ("train.csv", "validation.csv", "class_mapping.json")):
            raise ValueError(f"Training manifest checksum mismatch for {name}")
        if summary.get("training_samples") != len(manifests["train"]) or summary.get("validation_samples") != len(manifests["validation"]):
            raise ValueError(f"Training sample counts mismatch for {name}")
        counts = [sum(int(row["class_index"]) == index for row in manifests["train"]) for index in range(6)]
        if summary.get("training_class_counts") != counts:
            raise ValueError(f"Training class counts mismatch for {name}")
        history = read_csv(directory / "history.csv")
        for index, row in enumerate(history, 1):
            if int(row["epoch"]) != index:
                raise ValueError(f"Invalid history epoch ordering for {name}")
            for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
                value = float(row[key])
                if not np.isfinite(value) or value < 0 or ("accuracy" in key and value > 1):
                    raise ValueError(f"Invalid training history value for {name}")
        groups = {"training": history} if name == "custom_cnn" else {
            stage: [row for row in history if row["stage"] == stage] for stage in ("stage1", "stage2")}
        if name != "custom_cnn":
            if [row["stage"] for row in history] != [stage for stage, rows in groups.items() for _ in rows]:
                raise ValueError(f"Invalid history stage ordering for {name}")
            if any(int(row["stage_epoch"]) != index for rows in groups.values() for index, row in enumerate(rows, 1)):
                raise ValueError(f"Invalid stage-local epoch ordering for {name}")
        best = {}
        for stage, rows in groups.items():
            losses = np.asarray([float(row["val_loss"]) for row in rows])
            if not losses.size or not np.isfinite(losses).all():
                raise ValueError(f"Invalid validation history for {name}")
            index = int(losses.argmin())
            best[stage] = {"epoch": index + 1, "loss": float(losses[index]), "accuracy": float(rows[index]["val_accuracy"])}
            recorded = summary if name == "custom_cnn" else summary["stages"][stage]
            metrics = recorded["best_epoch_validation_metrics"] if name == "custom_cnn" else {
                "loss": recorded["validation_loss"], "accuracy": recorded["validation_accuracy"]}
            if (recorded["epochs_completed"] != len(rows) or recorded["best_epoch"] != index + 1
                    or not all(np.isclose(metrics[key], best[stage][key], atol=1e-6, rtol=0) for key in ("loss", "accuracy"))):
                raise ValueError(f"Training history/summary mismatch for {name}")
        selected = "training" if name == "custom_cnn" else min(groups, key=lambda stage: best[stage]["loss"])
        stage_checksums = {}
        if name != "custom_cnn":
            stage_checksums = {stage: sha256_file(directory / f"{stage}_best.keras") for stage in groups}
            if (summary.get("selected_stage") != selected or summary.get("best_epoch") != best[selected]["epoch"]
                    or summary.get("pretrained_weight_source") != MODEL_CONFIGS[name]["weight_source"]
                    or sha256_file(checkpoint) != stage_checksums[selected]):
                raise ValueError(f"{name} selected checkpoint provenance mismatch")
            recorded = summary.get("validation_metrics", {})
            if not all(np.isclose(recorded.get(f"validation_{key}", np.nan), best[selected][key], atol=1e-6, rtol=0) for key in ("loss", "accuracy")):
                raise ValueError(f"{name} selected validation metrics mismatch")
        if name == "resnet50":
            if (summary.get("input_shape") != [224, 224, 3] or summary.get("include_top") is not False
                    or summary.get("dense_units") != 128 or summary.get("dropout") != 0.3
                    or summary.get("normalization") != "ResNet50 RGB to BGR, ImageNet mean subtraction inside model"
                    or summary.get("batch_normalization") != "frozen; backbone called with training=False in both stages"
                    or not isinstance(summary.get("fine_tune_layers"), int) or summary["fine_tune_layers"] < 1
                    or recorded.get("best_epoch") != best[selected]["epoch"]):
                raise ValueError("Invalid ResNet50 training configuration")
        batch_size = summary.get("batch_size")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"Invalid training batch size for {name}")
        duration = float(summary["duration_seconds"])
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid training duration")
        provenance[name] = {
            "model_sha256": sha256_file(checkpoint), "saved_file_bytes": checkpoint.stat().st_size,
            "summary_sha256": sha256_file(summary_path), "history_sha256": sha256_file(directory / "history.csv"),
            "training_duration_seconds": duration, "validation_loss": best[selected]["loss"],
            "validation_accuracy": best[selected]["accuracy"], "best_epoch": best[selected]["epoch"],
            "selected_stage": selected, "parameters": summary.get("model_parameters", summary.get("parameters")),
            "training_batch_size": batch_size, "stage_checkpoint_sha256": stage_checksums,
        }
    return manifests["test"], checksums, provenance


def artifact_paths(output_dir, figures_dir, model_names=None):
    model_names = resolve_model_names(model_names)
    paths = [output_dir / name for name in ("model_comparison.csv", "evaluation_summary.json")]
    paths += [output_dir / f"{name}_{suffix}" for name in model_names for suffix in ("metrics.json", "classification_report.csv", "predictions.csv")]
    paths += [figures_dir / f"{name}_{suffix}.png" for name in model_names for suffix in ("confusion_matrix", "normalized_confusion_matrix", "misclassified")]
    if "resnet50" in model_names:
        paths += [figures_dir / f"{name}_{metric}.png" for name in model_names for metric in ("accuracy", "loss")]
    return paths + [figures_dir / "model_comparison.png", figures_dir / "per_class_f1_comparison.png"]


def load_checkpoint(root, name, parameters):
    """Register custom preprocessing before deserialization; never compile."""
    config = MODEL_CONFIGS[name]
    module = importlib.import_module(config["module"]) if "module" in config else None
    model = tf.keras.models.load_model(Path(root) / f"models/{name}/best_model.keras", compile=False)
    if model.input_shape != (None, 224, 224, 3) or model.output_shape != (None, 6) or model.count_params() != parameters:
        raise ValueError(f"Checkpoint shape/parameter count mismatch for {name}")
    if name == "resnet50":
        preprocessing = model.get_layer("resnet50_preprocessing")
        probe = tf.constant([[[[0., 127.5, 255.], [255., 0., 127.5]]]])
        if not isinstance(preprocessing, module.ResNet50Preprocessing) or not np.allclose(
            preprocessing(probe), tf.keras.applications.resnet50.preprocess_input(probe), atol=1e-6, rtol=0,
        ):
            raise ValueError("Missing expected internal normalization for resnet50")
    else:
        scaling = model.get_layer("rescaling")
        if not isinstance(scaling, tf.keras.layers.Rescaling) or not np.allclose([scaling.scale, scaling.offset], config["rescaling"]):
            raise ValueError(f"Missing expected internal normalization for {name}")
    return model


def write_csv(path, rows):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_models(root=PROJECT_ROOT, output_dir=None, figures_dir=None, warmup=5, repeats=30, expected_test_samples=379,
                    model_names=None):
    root = Path(root).resolve()
    model_names = resolve_model_names(model_names)
    extended = "resnet50" in model_names
    output_dir = Path(output_dir or root / ("reports/evaluation_v2" if extended else "reports/evaluation")).resolve()
    figures_dir = Path(figures_dir or root / ("reports/figures_v2" if extended else "reports/figures")).resolve()
    if min(warmup, repeats) < 1:
        raise ValueError("Benchmark warmup and repeats must be positive")
    for destination in (output_dir, figures_dir):
        protected_directories = [root / "models", root / "data", root / "src"]
        if extended:
            protected_directories += [root / "reports/evaluation", root / "reports/figures"]
        for protected in protected_directories:
            if destination == protected or destination.is_relative_to(protected) or protected.is_relative_to(destination):
                raise ValueError("Evaluation output must be separate from training artifacts, data and source")
    if output_dir == figures_dir or output_dir.is_relative_to(figures_dir) or figures_dir.is_relative_to(output_dir):
        raise ValueError("Evaluation outputs and figures must use separate directories")
    if any(path.exists() for path in artifact_paths(output_dir, figures_dir, model_names)):
        raise FileExistsError("Evaluation artifacts already exist; choose fresh output and figure directories")
    rows, checksums, provenance = validate_provenance(root, expected_test_samples, model_names)
    dataset_dir = root / "data/raw/dataset-resized"
    for row in rows:
        path = (dataset_dir / row["path"]).resolve()
        if not path.is_relative_to(dataset_dir.resolve()) or sha256_file(path) != row["sha256"]:
            raise ValueError(f"Test image checksum mismatch: {row['path']}")
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    dataset = build_dataset("test", processed_dir=root / "data/processed", dataset_dir=dataset_dir,
                            batch_size=32, seed=42, augment=False)
    results, comparisons, records_by_model = {}, [], {}
    reference = None
    for name in model_names:
        model = None
        try:
            with tf.device("/CPU:0"):
                model = load_checkpoint(root, name, provenance[name]["parameters"])
                probabilities, first_image = collect_predictions(model, dataset, rows)
                if reference is None:
                    reference = first_image
                elif not np.array_equal(reference.numpy(), first_image.numpy()):
                    raise ValueError("Models received different benchmark input images")
                metrics = calculate_metrics(np.asarray([int(row["class_index"]) for row in rows]), probabilities)
                latency = benchmark_cpu(model, reference, warmup, repeats)
        finally:
            del model
            tf.keras.backend.clear_session()
            gc.collect()
        records_by_model[name] = prediction_records(rows, probabilities)
        metrics.update({"provenance": provenance[name], "test_manifest_sha256": checksums["test.csv"], "latency": latency})
        results[name] = metrics
        comparisons.append({"model": name, **{key: metrics[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1", "sparse_categorical_crossentropy")},
                            **provenance[name], **{f"latency_{key}": value for key, value in latency.items()}})
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name in model_names:
        write_json(output_dir / f"{name}_metrics.json", results[name])
        write_csv(output_dir / f"{name}_classification_report.csv", [{"class": label, **results[name]["per_class"][label]} for label in CLASS_MAPPING])
        write_csv(output_dir / f"{name}_predictions.csv", records_by_model[name])
        save_model_figures(name, results[name], records_by_model[name], dataset_dir, figures_dir)
        if extended:
            save_training_figures(name, read_csv(root / f"models/{name}/history.csv"), figures_dir)
    write_csv(output_dir / "model_comparison.csv", comparisons)
    save_comparison_figures(comparisons, results, figures_dir)
    summary = {
        "status": "completed", "sample_count": len(rows), "class_mapping": CLASS_MAPPING,
        "manifest_checksums": checksums, "models": provenance, "batch_size": 32, "augmentation": False,
        "additional_normalization": False,
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "benchmark": {"device": "/CPU:0", "batch_size": 1, "warmup_iterations": warmup, "repeats": repeats,
                      "input_path": rows[0]["path"], "input_shape": list(reference.shape), "input_dtype": reference.dtype.name,
                      "input_tensor_sha256": hashlib.sha256(reference.numpy().tobytes()).hexdigest(),
                      "timing": "eager model(image, training=False) plus numpy materialization; excludes loading, decoding and resize",
                      "platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                      "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads(),
                      "inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads(),
                      "thread_setting_zero_means": "TensorFlow runtime default", "sequential_models": True,
                      "tf_enable_onednn_opts": os.environ.get("TF_ENABLE_ONEDNN_OPTS", "runtime default")},
        "application_candidate": "mobilenet_v2",
        "candidate_basis": ("existing application candidate retained; not selected by held-out results" if extended
                            else "validation performance; not held-out optimization"),
        "provenance_limitations": "Checksums establish current consistency; historical summaries are not cryptographically signed attestations of checkpoint training or universal test non-access.",
        "checkpoint_size_note": "saved_file_bytes measures the checkpoint on disk, not runtime memory consumption",
    }
    write_json(output_dir / "evaluation_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_CONFIGS), help="Default: custom_cnn mobilenet_v2; include resnet50 for isolated v2 outputs")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--validate-only", action="store_true", help="Check metadata/hashes only; no test images, model loading or inference")
    args = parser.parse_args(argv)
    options = {"model_names": resolve_model_names(args.models)} if args.models is not None else {}
    if min(args.warmup, args.repeats) < 1:
        parser.error("warmup and repeats must be positive")
    if args.validate_only:
        rows, checksums, provenance = validate_provenance(**options)
        print(json.dumps({"status": "provenance_validated_evaluation_pending", "test_manifest_rows": len(rows),
                          "manifest_checksums": checksums, "models": provenance}, indent=2))
    else:
        print(json.dumps(evaluate_models(output_dir=args.output_dir, figures_dir=args.figures_dir,
                                         warmup=args.warmup, repeats=args.repeats, **options), indent=2))


if __name__ == "__main__":
    main()
