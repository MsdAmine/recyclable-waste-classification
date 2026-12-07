# EcoSort AI — Recyclable Waste Classification

EcoSort AI is an academic Deep Learning project exploring automatic classification
of recyclable waste images using the TrashNet dataset. It compares a Custom CNN
with MobileNetV2 and ResNet50 transfer learning. A local FastAPI backend and React interface
provide image classification, transparent model insights and project context.

## Fast local startup

For an installed checkout with **valid local checkpoints and artifact metadata**:

```powershell
.\scripts\start.ps1 -Mode Development
```

For the existing production build:

```powershell
npm --prefix frontend run build  # explicit build step; needed after frontend changes
.\scripts\start.ps1 -Mode ProductionPreview
```

Application: **http://127.0.0.1:5173**. API documentation:
**http://127.0.0.1:8000/docs**. Leave the launcher terminal open; press **Q** or
**Ctrl+C** to stop its services. The launcher resolves paths from its own location,
so it can also be invoked by absolute path from another working directory. It
checks prerequisites and occupied ports, never installs/builds/downloads/trains
automatically, and writes ignored diagnostic logs under `logs/startup/`.
Production-preview serves a local Vite build; it is not a public production deployment.

**A fresh clone does not contain trained models, datasets or evaluation results
and cannot classify images until the required artifacts are supplied or generated.**
See installation and artifact requirements below. For a timed walkthrough, use
[the 3–5 minute demonstration guide](docs/demo-guide.md).

## Academic context

Subject 27: **Détection et classification automatique des déchets recyclables**.
The application classifies images; object detection and localization
are not implemented.

## Objectives

- Prepare reproducible training, validation, and test splits without data leakage.
- Compare Custom CNN, MobileNetV2 and ResNet50 using accessible hardware.
- Evaluate accuracy, precision, recall, and F1-score, with confusion matrices and
  training curves.
- Provide an image classification interface and document model limitations.

Experiments use fixed random seeds, apply augmentation only to training data, and
keep preprocessing consistent between training and inference. Test data stays
separate from training and model selection.

## Technologies

Python 3.11.9, TensorFlow with its integrated `tf.keras` API, NumPy, Pandas,
Matplotlib, Seaborn, Scikit-learn, Pillow, JupyterLab, Pytest, FastAPI, Uvicorn,
Pydantic, python-multipart, and HTTPX. The frontend uses React, TypeScript, Vite,
Tailwind CSS, React Router, Lucide React, Recharts, Motion and Vitest.
Exact direct dependency versions are pinned in `requirements.txt`.
TensorFlow is configured for native Windows CPU use; no GPU is required.

## Project structure

```text
data/
  raw/             # TrashNet archive, source record, audit, and images (ignored)
  processed/       # Prepared data and splits (ignored)
notebooks/         # Dataset exploration notebook
src/
  __init__.py
  data/            # Acquisition, validation, splitting, and tf.data pipelines
  models/          # Custom CNN, MobileNetV2 and ResNet50 architectures
  training/        # Training entry points and artifact utilities
  evaluation/      # Evaluation, comparison and visualization
  inference/       # Framework-independent upload preprocessing and prediction
backend/           # FastAPI configuration, schemas, routes and model service
frontend/          # React classifier, insights and project pages
scripts/start.ps1   # Local development / production-preview launcher
models/            # Generated model artifacts (ignored)
tests/             # Environment and dataset tests
reports/
  figures/         # Generated figures (ignored)
docs/              # Project documentation
requirements.txt   # Pinned direct dependencies
```

Python packages contain `__init__.py`; other empty directories contain `.gitkeep`.
The root `models/` directory stores artifacts, while `src/models/` contains
Python source code. Virtual environments, datasets, model outputs, and generated
figures must stay out of Git. Directory placeholders remain eligible for tracking.

## Windows environment setup

Reference environment: **64-bit Python 3.11.9**, **Node 24.14.1**, **npm 11.11.0**,
and **Windows PowerShell 5.1**. The launcher accepts Node 24.x or 26+ and npm 11+;
Node 24.14.1 is the tested reference. Python must be exactly 3.11.9 for this setup.
Native Windows TensorFlow also requires the Microsoft Visual C++ Redistributable
for Visual Studio 2015–2022 (x64); see the
[TensorFlow installation prerequisites](https://www.tensorflow.org/install/pip).
No CUDA installation is needed. Install Python with the Windows `py` launcher and
Node/npm on PATH. Verify them with `py -0p`, `node --version`, and `npm.cmd --version`.

### Fresh clone and installation

```powershell
git clone https://github.com/MsdAmine/recyclable-waste-classification.git
cd recyclable-waste-classification
```

The Python launcher may default to another version. Select Python 3.11 explicitly
and verify its patch version before creating the local environment:

```powershell
py -3.11 -c "import sys; print(sys.version); assert sys.version_info[:3] == (3, 11, 9), sys.version"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); print(sys.version); assert sys.version_info[:3] == (3, 11, 9); assert sys.prefix != sys.base_prefix"
```

Install dependencies using only the environment's Python executable:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
npm --prefix frontend ci
```

Activation is optional; all commands here work without activating the environment
or changing PowerShell's execution policy. Use `tf.keras` in project code; Keras
is installed transitively by TensorFlow and is not a separate direct requirement.
The pins cover direct dependencies, not a complete transitive lockfile.

### Required artifacts and explicit reproduction

Installing dependencies alone does not create a trained classifier. Either obtain
an intact, matching local artifact bundle, or explicitly run the workflows below.
The startup script does neither. Full readiness requires:

- `data/processed/class_mapping.json` with the six alphabetical labels.
- `models/{custom_cnn,mobilenet_v2,resnet50}/`, each containing
  `best_model.keras`, `history.csv`, and `training_summary.json`.
- `reports/evaluation_v2/evaluation_summary.json`, `model_comparison.csv`, and
  `{custom_cnn,mobilenet_v2,resnet50}_metrics.json`, from the same evaluation run
  and consistent with checkpoint/summary/history hashes. Other CSVs and figures
  remain part of the reproducible results.
- Both transfer models' stage checkpoints are used for provenance validation;
  keep the full training artifact directories together.

The API can start degraded without these files, but missing models cannot predict
and missing results cannot populate Insights. The frontend never invents values or
silently substitutes another model. Camera use and file upload do not require the
raw dataset once valid local inference artifacts are available.

For a **fresh artifact set only**, these are the explicit, potentially long-running
commands. They download data/ImageNet weights, train and evaluate only when you
choose to execute them; the launcher never runs training or evaluation:

```powershell
.\.venv\Scripts\python.exe -m src.data.download
.\.venv\Scripts\python.exe -m src.data.prepare
.\.venv\Scripts\python.exe -m src.data.pipeline
.\.venv\Scripts\python.exe -m src.training.train_cnn --epochs 25 --batch-size 32 --learning-rate 0.001 --output-dir models/custom_cnn
.\.venv\Scripts\python.exe -m src.training.train_mobilenet --stage1-epochs 10 --stage2-epochs 10 --stage1-learning-rate 0.001 --stage2-learning-rate 0.00001 --batch-size 32 --fine-tune-layers 30 --output-dir models/mobilenet_v2
.\.venv\Scripts\python.exe -m src.training.train_resnet50 --stage1-epochs 10 --stage2-epochs 10 --batch-size 16 --fine-tune-layers 30 --output-dir models/resnet50
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_models --models custom_cnn mobilenet_v2 resnet50 --validate-only
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_models --models custom_cnn mobilenet_v2 resnet50 --output-dir reports/evaluation_v2 --figures-dir reports/figures_v2 --warmup 5 --repeats 30
```

Existing outputs are protected from overwriting. Preserve historical runs; use
fresh output locations for deliberate new experiments and configure artifact paths
consistently afterward. Generated datasets, processed manifests, checkpoints,
training histories, evaluation outputs, builds and launcher logs are excluded from
Git. Their placeholders are tracked; they are not an artifact-distribution mechanism.
Fixed seeds support reproduction but do not guarantee identical results across
software/hardware changes.

### Startup and camera troubleshooting

- **Missing `.venv` or frontend dependencies:** follow the installation commands;
  the launcher will not install anything for you.
- **Missing preview build:** run `npm --prefix frontend run build`, then use
  `-Mode ProductionPreview`. Preview serves the existing build, including its
  build-time `VITE_API_BASE_URL`; rebuild after changing that setting.
- **Missing checkpoints, mapping or evaluation artifacts:** inspect
  `http://127.0.0.1:8000/api/health`, `/api/models`, and `/api/experiments`. Supply
  matching files or intentionally reproduce them. Restart after changing artifacts.
  `API degraded` means the backend is reachable but models, metrics, experiment
  histories or another readiness check are unavailable. `API disconnected` means
  no check received an HTTP response. Use **Retry connection** after recovery.
- **Occupied ports:** the launcher refuses to start on occupied 8000/5173 ports
  and never terminates their owners. Identify them with
  `Get-NetTCPConnection -LocalPort 8000,5173 -State Listen -ErrorAction SilentlyContinue`;
  stop your own prior launcher/terminal or use the manual service commands with
  deliberate port, API URL and CORS changes. Never kill an unidentified process.
- **Startup failure:** inspect the printed error and the per-run backend/frontend
  log files in `logs/startup/`. The launcher's Windows Job Object closes only its
  own process tree on failure, Q, Ctrl+C, or host termination. Finish active
  requests before stopping; shutdown does not drain in-flight work.
- **Script blocked by execution policy:** if permitted on your machine, use a
  one-process invocation such as
  `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Mode Development`.
  No system-wide policy change is required.
- **Unavailable camera:** allow browser permission, close other camera-using apps,
  and use localhost or a secure context. Denial, absent hardware or unsupported
  browsers leave **Choose an image** available. Closing/cancelling/navigating away
  stops tracks and ignores delayed permission/capture callbacks. Physical-camera
  verification is separate from simulated browser tests.

## Tests and environment verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('CPUs:', tf.config.list_physical_devices('CPU')); print('GPUs:', tf.config.list_physical_devices('GPU'))"
.\.venv\Scripts\python.exe -m jupyterlab --version
.\.venv\Scripts\python.exe -m uvicorn --version
```

The smoke tests import all required libraries, verify an exact CPU tensor
operation, instantiate a tiny `tf.keras` CNN and run a synthetic forward pass, and
enumerate devices. They use seed `42` for model initialization and require no
dataset, training, saved models, or running application. At least one CPU must be
visible; an empty GPU list is expected and accepted for this Windows CPU setup.

## TrashNet acquisition and preparation

Dataset attribution: **Gary Thung and Mindy Yang**,
[TrashNet](https://github.com/garythung/trashnet), collected for Stanford CS229.
This project uses the upstream
[dataset-resized.zip](https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip)
archive, rather than the separate full-resolution dataset. The upstream repository
includes an [MIT license](https://github.com/garythung/trashnet/blob/master/LICENSE).

Run from the repository root using the existing environment:

```powershell
.\.venv\Scripts\python.exe -m src.data.download
.\.venv\Scripts\python.exe -m src.data.prepare
.\.venv\Scripts\python.exe -m src.data.pipeline
.\.venv\Scripts\python.exe -m pytest -q
```

The downloader reuses the archive on later runs, checks its recorded SHA-256,
validates ZIP destinations and CRCs, and verifies existing extracted files rather
than overwriting differing content. macOS resource forks and `.DS_Store` files are
excluded from extraction/auditing. Count mismatches, unexpected dataset files, and
corrupted images are reported and stop preparation. Duplicate label conflicts are
reported and retained, with the grouping policy below.

Local records:

- `data/raw/source.json`: source URL, archive size and SHA-256.
- `data/raw/validation_report.json`: image inventory, hashes, dimensions,
  corruption, duplicates, and count discrepancies.
- `data/processed/train.csv`, `validation.csv`, `test.csv`: reproducible relative
  paths, original labels, class indices, byte hashes, and decoded-pixel hashes.
- `data/processed/class_mapping.json`, `split_summary.json`, and
  `validation_report.json`: mapping, split configuration/counts, and fresh audit.

Observed archive SHA-256:

```text
0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2
```

The checksum identifies the acquired bytes; it is not an independently published
upstream authenticity guarantee. The source URL follows the mutable `master`
branch; later archive changes require explicit review of the local source record.

### Observed statistics and split distribution

| Class (index) | Images | Train | Validation | Test |
|---|---:|---:|---:|---:|
| cardboard (0) | 403 | 282 | 61 | 60 |
| glass (1) | 501 | 350 | 75 | 76 |
| metal (2) | 410 | 287 | 62 | 61 |
| paper (3) | 594 | 416 | 89 | 89 |
| plastic (4) | 482 | 336 | 74 | 72 |
| trash (5) | 137 | 96 | 20 | 21 |
| **Total** | **2527** | **1767** | **381** | **379** |

All 2,527 images match expected class counts and decode successfully: **0 corrupted
images**, all **512×384**, **RGB**, and **3 channels**. Paper/trash imbalance is
**4.34:1**. There are **3 exact duplicate pairs** (6 files, 3 redundant copies),
confirmed by both byte SHA-256 and decoded RGB pixels. All have conflicting labels:

- `glass/glass115.jpg` and `metal/metal91.jpg`.
- `glass/glass176.jpg` and `plastic/plastic152.jpg`.
- `glass/glass389.jpg` and `plastic/plastic332.jpg`.

No files are removed or relabeled. Splitting uses seed **42**, targets **70/15/15**,
and stratifies unique decoded-pixel groups. A mixed-label group's alphabetical
first label is its split stratum only; every member retains its original label.
Whole groups remain within one split, preventing exact-duplicate leakage. Ratios
are approximate because groups have different sizes. Every split contains all six
classes, and mapping always follows alphabetical class order.

### Exploration notebook

`notebooks/01_dataset_exploration.ipynb` recomputes overview, class distribution,
seeded samples, dimensions/channels, imbalance, corruption, and duplicates.
Register a kernel inside `.venv` to ensure notebook execution uses this environment:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name ecosort-ai --display-name "EcoSort AI (.venv)"
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute notebooks/01_dataset_exploration.ipynb --output 01_dataset_exploration.executed.ipynb --output-dir data/processed --ExecutePreprocessor.timeout=180 --ExecutePreprocessor.kernel_name=ecosort-ai
```

The source notebook has no generated outputs. The executed copy stays ignored in
`data/processed/`. Figures are generated at `reports/figures/class_distribution.png`
and `reports/figures/sample_images.png`, also ignored.

### Reusable image pipelines and limitations

Use `from src.data.pipeline import build_dataset`, then
`build_dataset("train")`, `build_dataset("validation")`, or `build_dataset("test")`.
Each yields float32 RGB images of shape `(batch, 224, 224, 3)` and int32 class labels;
batch size defaults to **32**, retaining the final partial batch. Pixel values stay
in **[0,255]**; saved models provide their own normalization. Decode/resize,
batching and prefetching are shared. Training alone uses seeded shuffling,
horizontal flipping, rotation up to 18 degrees, and zoom within 10 percent.
Validation and test preserve manifest order and apply no augmentation.

Exact matching cannot identify near duplicates or shared objects/capture sessions.
The retained label conflicts can affect later training/evaluation. Class imbalance,
small dataset size, isolated objects and mostly plain backgrounds limit expected
generalization to cluttered scenes and different cameras/lighting. Resizing to a
square distorts aspect ratio. Held-out scores are reported below; model selection
uses training/validation only. Dataset tests run offline with
synthetic fixtures; an additional local-data integration check runs when prepared
TrashNet manifests are present.

## Baseline Custom CNN

`src.models.custom_cnn.build_custom_cnn()` builds a `tf.keras` model accepting
224×224×3 RGB values in [0,255]. Rescaling by 1/255 is inside the saved model.
Four blocks use 16, 32, 64 and 128 filters, each with Conv2D (3×3, same padding),
BatchNormalization, ReLU and 2×2 MaxPooling2D. GlobalAveragePooling2D feeds Dense
(128, ReLU), Dropout (0.3) and Dense (6, Softmax). The model has **115,686 total
parameters**, including 480 non-trainable BatchNormalization parameters.

The training CLI reuses existing train and validation manifests and alphabetical
class mapping. It never evaluates the test split or modifies the manifests.
Training uses seed 42, deterministic TensorFlow operations, Adam (learning rate
0.001), SparseCategoricalCrossentropy, batch size 32 and up to 25 epochs. Balanced
class weights are computed only from training labels: N / (6 × class count).
Training augmentation stays in the shared pipeline; validation is not augmented.

Callbacks monitor `val_loss`: EarlyStopping (patience 5, restore best weights),
ReduceLROnPlateau (patience 2, factor 0.5) and ModelCheckpoint (best full model).
Training records accuracy and loss for both training and validation. Weighted
training loss and unweighted validation loss need not be directly comparable.

Full training command:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_cnn --epochs 25 --batch-size 32 --learning-rate 0.001 --output-dir models/custom_cnn
```

Default full-training artifacts:

- `models/custom_cnn/best_model.keras`: full model at minimum validation loss.
- `models/custom_cnn/history.csv`: actual epoch-level training/validation history.
- `models/custom_cnn/training_summary.json`: actual hyperparameters, model config,
  parameter count, elapsed fitting time, best epoch and its validation loss and
  accuracy, class weights, software versions, and SHA-256 checksums of the used
  train/validation manifests and class mapping.
- `reports/figures/custom_cnn_accuracy.png` and `custom_cnn_loss.png`: curves from
  actual history.

All artifacts are ignored. Existing artifacts are not overwritten: select a fresh
`--output-dir` for another run; custom directories receive curves in their own
`figures/` subdirectory. Synthetic smoke tests use temporary directories, are
explicitly marked `synthetic`, and cannot target the default full-training output
or figures directories. Run the complete tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Experimental results

The Custom CNN was trained locally using the prepared TrashNet dataset.

| Metric | Result |
|---|---:|
| Training samples | 1767 |
| Validation samples | 381 |
| Model parameters | 115686 |
| Completed epochs | 23 |
| Best epoch | 18 |
| Best epoch validation accuracy | 68.77% |
| Best validation loss | 0.8372 |
| Training duration | 1036.23 seconds |

Early stopping restored the best model from epoch 18.
The test split has not been evaluated.

Fixed seeds do not guarantee identical results across TensorFlow or hardware
versions. Precision, recall, F1-score, confusion matrices and held-out test
evaluation belong to the later evaluation stage.


## MobileNetV2 transfer learning

`src.models.mobilenet_v2.build_mobilenet_v2(weights="imagenet")` accepts 224×224×3
RGB values in [0,255]. Internal Rescaling (1/127.5, offset -1) converts inputs to
[-1,1] and stays inside the serialized model. The MobileNetV2 backbone uses
ImageNet weights, `include_top=False` and `alpha=1.0`. Its head is global average
pooling, Dense(128, ReLU), Dropout(0.3) and Dense(6, Softmax). Offline tests use
`weights=None`; those random-weight results are not transfer-learning results.

The trainer reuses the same train/validation manifests, alphabetical class
mapping, training-only balanced class weights, seed 42 and batch size 32 as the
Custom CNN. No test split is evaluated. Both stages use SparseCategoricalCrossentropy
and record training/validation loss and accuracy:

1. **Feature extraction:** freeze the whole backbone; train for up to 10 epochs
   using Adam with learning rate 0.001.
2. **Fine-tuning:** reload the best Stage 1 checkpoint, then unfreeze only the
   last 30 backbone layers except BatchNormalization. Recompile using a fresh
   Adam optimizer with learning rate 0.00001; train for up to 10 epochs.

BatchNormalization stays frozen, and the backbone is explicitly called with
`training=False` in both stages. Each stage gets independent callbacks monitoring
`val_loss`: EarlyStopping (patience 3, restore best weights), ReduceLROnPlateau
(patience 2, factor 0.5), and a best-model checkpoint. The minimum validation losses
from both stages determine the overall best model; ties favor Stage 1. Fine-tuning
is not assumed to improve validation performance.

Full training command:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_mobilenet --stage1-epochs 10 --stage2-epochs 10 --stage1-learning-rate 0.001 --stage2-learning-rate 0.00001 --batch-size 32 --fine-tune-layers 30 --output-dir models/mobilenet_v2
```

This command may download the standard Keras ImageNet weights on first use.
Synthetic tests never request these weights. To run the offline test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Artifacts generated only when training is run:

- `models/mobilenet_v2/stage1_best.keras`, `stage2_best.keras`: independent best
  stage checkpoints; `best_model.keras` is an exact copy of the selected winner.
- `models/mobilenet_v2/history.csv`: actual history, with stage, stage-local epoch,
  and cumulative epoch identifiers.
- `models/mobilenet_v2/training_summary.json`: actual metrics, winning stage and
  stage-local best epoch, stage durations, parameter/trainable-parameter counts,
  learning rates, hyperparameters, ImageNet weight source, class mapping/weights,
  software versions, and train/validation manifest plus mapping SHA-256 checksums.
- `reports/figures/mobilenet_v2_accuracy.png` and `mobilenet_v2_loss.png`: actual
  history curves with the stage transition marked.

Artifacts remain ignored. Existing run artifacts cannot be overwritten; choose a
new `--output-dir` for another run. A custom output directory gets its own
`figures/` subdirectory. Synthetic runs require `weights=None` and temporary output
paths separate from default training directories. Custom CNN code and artifacts
remain unchanged. Full training results are documented below; dataset limitations still apply.

## ResNet50 transfer learning

`src.models.resnet50.build_resnet50(weights="imagenet")` accepts float32
224x224x3 RGB images in [0,255]. A registered, serializable preprocessing layer
converts RGB to BGR and subtracts ImageNet means, matching
`tf.keras.applications.resnet50.preprocess_input`. Normalization stays inside the
saved model; do not rescale inputs separately. When loading a checkpoint in a new
Python process, import `src.models.resnet50` first to register this layer.

The ImageNet ResNet50 backbone (`include_top=False`) feeds global average pooling,
Dense(128, ReLU), Dropout(0.3), and Dense(6, Softmax). The trainer follows the
MobileNetV2 conventions: frozen backbone for up to 10 epochs with Adam 1e-3,
then reload the best Stage 1 checkpoint and fine-tune the last 30 backbone layers
except BatchNormalization for up to 10 epochs with a new Adam optimizer at 1e-5.
Backbone BatchNormalization stays frozen and in inference mode. Both stages use
independent val_loss checkpoints, EarlyStopping patience 3, and
ReduceLROnPlateau patience 2/factor 0.5. The lowest validation loss selects the
final checkpoint across stages; ties favor Stage 1.

Existing manifests, training-only augmentation/class weights, seed 42 are reused. The default batch size is 32; the recorded experiment used 16. No test split is evaluated. Epochs, learning rates, batch size,
fine-tuning layer count, and output directory are configurable:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_resnet50 --stage1-epochs 10 --stage2-epochs 10 --stage1-learning-rate 0.001 --stage2-learning-rate 0.00001 --batch-size 32 --fine-tune-layers 30 --output-dir models/resnet50
```

The first training run may download ImageNet weights. Offline tests use
`weights=None`. Training will generate ignored `models/resnet50/` artifacts:
`stage1_best.keras`, `stage2_best.keras`, selected `best_model.keras`, staged
`history.csv`, and `training_summary.json` containing actual metrics, timings,
parameter counts, configuration, software versions and manifest checksums.
Accuracy/loss curves go to `reports/figures/resnet50_{accuracy,loss}.png`.
Existing artifacts are never overwritten; a custom output directory receives its
own `figures/` subdirectory. Synthetic runs require isolated temporary directories.

**ResNet50 training and held-out test evaluation are complete.** ResNet50 is now
available in the v1.1.0 application alongside Custom CNN and MobileNetV2.
It is larger and more resource-intensive than MobileNetV2.

## Current development status

- Issue #1: Project initialization completed.
- Issue #3: Dataset acquisition and preprocessing completed.
- Issue #5: Custom CNN implementation and training completed.
- Issue #7: MobileNetV2 implementation and training completed.
- Issue #9: Final model evaluation and comparison completed.
- Issue #11: Local FastAPI inference service completed.
- Issue #13: React classifier, insights dashboard and project pages implemented.
- Issue #15: Camera/status integration corrections, local launcher and demo guide implemented.
- Issue #19: ResNet50 architecture, two-stage trainer and full CPU training completed.
- Issue #21: Three-model scientific evaluation completed successfully.
- Issue #23: Three-model FastAPI/React integration implemented; final live verification remains separate.
- Public deployment remains outside the current scope.

## MobileNetV2 experimental results

MobileNetV2 was trained locally using pretrained ImageNet weights
and the same dataset splits as the Custom CNN.

| Metric | Feature extraction | Fine-tuning |
|---|---:|---:|
| Completed epochs | 10 | 9 |
| Best epoch | 9 | 6 |
| Validation accuracy at best loss | 84.51% | 85.30% |
| Minimum validation loss | 0.4311 | 0.4076 |
| Trainable parameters | 164742 | 1675462 |
| Training duration (seconds) | 377.21 | 352.52 |

The fine-tuned checkpoint was selected using minimum validation loss.

### Comparison with baseline

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Validation accuracy | 68.77% | 85.30% |
| Validation loss | 0.8372 | 0.4076 |
| Total parameters | 115686 | 2422726 |
| Training duration (seconds) | 1036.23 | 730.52 |

Transfer learning improved validation accuracy by approximately
16.54 percentage points. The highest observed MobileNetV2 validation
accuracy was 86.61%, but checkpoint selection was based on validation loss.

Both models have completed training and held-out evaluation. The local application
includes FastAPI and React; public deployment has not been performed.

## Historical two-model evaluation methodology (v1.0.0)

MobileNetV2 is the **preferred application candidate based on validation
performance**, not test-set optimization. Implementing evaluation does not change
that selection. Test results must be used for final reporting rather than tuning
models, preprocessing, or application selection.

The evaluator loads both existing `best_model.keras` checkpoints with
`tf.keras.models.load_model(..., compile=False)`. Before inference it checks the
alphabetical class mapping, training/validation manifest hashes, training sample
and class counts, full-training provenance, history/summary agreement, and
MobileNetV2 stage selection/checkpoint consistency. It requires 379 test manifest
rows and checks path/label validity and cross-split path/byte/pixel-hash overlap.
At evaluation time, test image bytes must also match the manifest hashes. Loaded
model shapes, parameter counts and internal Rescaling layers are checked.

Inspect metadata and provenance without loading models, opening test images, or
running inference:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_models --validate-only
```

Exact command for the held-out evaluation:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_models --output-dir reports/evaluation --figures-dir reports/figures --warmup 5 --repeats 30
```

Both models receive the same deterministic test pipeline: batch size 32, no
shuffling or augmentation, RGB values in [0,255], and **no additional
normalization**. Each batch's labels and sample count are checked against manifest
offsets; prediction CSV paths follow the same manifest order. Both model passes
must supply the identical first decoded/resized image for benchmarking.

Scikit-learn calculates accuracy, macro and weighted precision/recall/F1, and
per-class precision/recall/F1/support with all six labels in alphabetical order and
`zero_division=0`. Raw and row-normalized 6×6 confusion matrices preserve absent
classes; rows with no support remain zero. Unweighted sparse categorical
crossentropy is calculated from probabilities using Keras's numerical clipping.
No class weighting is applied to evaluation.

Generated evaluation artifacts (all ignored):

- `reports/evaluation/{custom_cnn,mobilenet_v2}_metrics.json`: aggregate and
  per-class metrics, confusion matrices, latency and checkpoint provenance.
- `reports/evaluation/{custom_cnn,mobilenet_v2}_classification_report.csv`:
  six per-class metric rows.
- `reports/evaluation/{custom_cnn,mobilenet_v2}_predictions.csv`: image path,
  actual/predicted labels and indices, confidence, correctness and all six named
  class probabilities. Confidence means maximum Softmax probability, not a
  calibrated probability of correctness.
- `reports/evaluation/model_comparison.csv`: test metrics, parameter counts, saved
  file sizes, recorded training duration/validation metrics, and inference latency.
- `reports/evaluation/evaluation_summary.json`: model, history, training summary
  and manifest SHA-256 checksums, versions, sample counts and benchmark conditions.
- `reports/figures/{custom_cnn,mobilenet_v2}_confusion_matrix.png`,
  `{custom_cnn,mobilenet_v2}_normalized_confusion_matrix.png` and
  `{custom_cnn,mobilenet_v2}_misclassified.png`.
- `reports/figures/model_comparison.png` and `per_class_f1_comparison.png`.

Misclassification grids select one error per actual class, then fill remaining
slots by sorted path, up to 12 examples. Images display true label, prediction and
confidence; zero-error models receive an explicit empty-error figure.

Latency uses CPU-only eager inference, batch size 1, the same predecoded/resized
first test image, five warm-up calls and 30 timed calls per model. Timing includes
the model call and output materialization to NumPy; it excludes model loading,
image decoding/resizing and pipeline setup. Mean, median and p95 milliseconds are
reported. Platform, processor, logical CPU count, TensorFlow thread settings and
oneDNN environment setting are recorded. Models are measured sequentially in one
process; CPU load, frequency and caching may affect results. This is a local
inference benchmark, not application request latency.

The evaluator refuses to overwrite any expected artifact. For a subsequent run,
choose fresh **both** `--output-dir` and `--figures-dir` directories. Output paths
cannot overlap model artifacts, data or source directories. Training artifacts and
summaries are read-only. Checksums establish current consistency, not signed
historical proof of checkpoint training or universal test non-access. Existing
duplicate-label, near-duplicate and generalization limitations still apply.

Automated evaluation tests use only temporary synthetic projects/images and small
models. The existing local dataset integration check compares manifests with the
recorded audit without decoding real held-out images. Held-out scores, confusion
matrices and latency results are documented below. FastAPI and React are documented
in the application sections.


## Three-model evaluation (Issue #21)

The evaluator additionally supports Custom CNN, MobileNetV2 and ResNet50 together.
**The three-model held-out test evaluation completed on December 7, 2026.**
The default two-model command and original `reports/evaluation/` and
`reports/figures/` artifacts remain supported. The stable v1.0.0 release retains
its original artifacts. The v1.1.0 application defaults to the separate
three-model `reports/evaluation_v2/` run.

Validate metadata and checksums only (no checkpoint loading, test-image decoding
or inference):

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_models --models custom_cnn mobilenet_v2 resnet50 --validate-only
```

Full three-model evaluation:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_models --models custom_cnn mobilenet_v2 resnet50 --output-dir reports/evaluation_v2 --figures-dir reports/figures_v2 --warmup 5 --repeats 30
```

Including `resnet50` also selects these v2 directories by default. The evaluator
registers `src.models.resnet50` before loading its checkpoint with `compile=False`.
It validates both transfer models' stage order, stage-local/cumulative epochs,
finite history values, best validation epochs, selected-stage checkpoint identity,
ImageNet weight source, and manifest provenance. ResNet50's recorded input/head
configuration and internal preprocessing are checked. All three receive the same
379 images in manifest order, raw float32 RGB [0,255], batch size 32, without
augmentation, shuffling or extra normalization. Models are loaded, evaluated and
benchmarked sequentially, then released before loading the next model.

The existing metrics/prediction/report schemas are retained with additive metadata.
`reports/evaluation_v2/` contains each model's metrics JSON, classification-report
CSV and predictions CSV, plus `model_comparison.csv` and `evaluation_summary.json`.
The comparison records parameter counts, checkpoint bytes, training duration,
**training batch size** (Custom CNN 32, MobileNetV2 32, ResNet50 16), selected
checkpoint validation metrics, test metrics and CPU mean/median/p95 latency.
Training batch sizes come from actual summaries; evaluation uses 32 for all models.
Checkpoint file size is disk storage, **not runtime memory consumption**.

`reports/figures_v2/` contains per-model raw/normalized confusion matrices,
deterministic misclassified-image grids, and accuracy/loss curves plotted directly
from the existing `history.csv` files. Transfer-learning curves mark the actual
fine-tuning boundary. It also contains `model_comparison.png` and
`per_class_f1_comparison.png` for all three models. CPU benchmarking uses the same
predecoded image, five warmups and 30 measured batch-size-1 calls, excluding model
loading and image decoding/resizing, as described above.

Both v2 directories are ignored except `.gitkeep` placeholders. Existing artifacts
cannot be overwritten; repeat runs require fresh output and figure directories.
Three-model outputs cannot overlap the original evaluation/figure directories,
checkpoints, datasets or source. Checkpoint selection remains based on validation
loss, and this evaluation does not change the application's MobileNetV2 selection.
Test scores must not drive further model tuning. Differing training batch sizes,
TrashNet label conflicts, limited dataset size and local CPU timing conditions
remain comparison limitations.

## Historical two-model held-out results (v1.0.0)

Both trained models were evaluated on the same 379 held-out
TrashNet test images, without retraining or additional normalization.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test accuracy | 70.18% | 84.70% |
| Test loss | 0.7940 | 0.5371 |
| Macro precision | 68.72% | 83.09% |
| Macro recall | 69.74% | 81.39% |
| Macro F1-score | 67.31% | 81.83% |
| Weighted F1-score | 70.59% | 84.44% |
| Correct predictions | 266 | 321 |
| Incorrect predictions | 113 | 58 |
| Mean CPU inference latency | 18.65 ms | 109.18 ms |

### Findings

- Transfer learning improved test accuracy by 14.51 percentage points.
- MobileNetV2 achieved better F1-scores across all six classes.
- Classification errors decreased by 48.67%.
- The Custom CNN remains smaller and faster during inference.
- Trash remains the most difficult category.
- MobileNetV2 remains the preferred deployment model based on validation performance.

CPU latency was measured using batch size 1, five warm-up iterations
and 30 repetitions, excluding model loading and image preprocessing.

Both models have completed training and held-out evaluation.
The local FastAPI and React application is available; public deployment is not included.

## FastAPI backend

The local API replaces the unused Streamlit scaffold. Backend-only dependencies
are pinned to FastAPI 0.165.1, Uvicorn 0.55.0, Pydantic 2.14.4,
python-multipart 0.0.34, and HTTPX 0.29.0 (API tests). Existing ML dependency pins
are unchanged. Install requirements in the existing environment, then start one
local worker from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Swagger is available at `http://127.0.0.1:8000/docs`; OpenAPI at `/openapi.json`.
A React UI is available in `frontend/`. Authentication, databases, microservices
and public deployment are not included. CORS allows only `http://localhost:5173`
and `http://127.0.0.1:5173`.

Architecture:

- `backend/main.py`: application factory and lifespan. Each checkpoint is loaded
  once per worker with `tf.keras.models.load_model(..., compile=False)`.
- `backend/config.py`, `schemas.py`, `routes/`, `services/`: configuration,
  validated response/metric schemas, REST endpoints and cached model/artifact state.
- `src/inference/predict.py`: framework-independent image validation, preprocessing,
  prediction validation and sorting guidance.

| Endpoint | Behavior |
|---|---|
| `GET /api/health` | Readiness and per-model availability; 200 when fully ready, 503 when degraded |
| `GET /api/models` | Supported identifiers, default and checkpoint/metric availability |
| `POST /api/predict` | Multipart `image` file and optional `model_id`; defaults to `mobilenet_v2` |
| `GET /api/metrics` | Available actual metrics and any unavailable models; 503 if none are available |
| `GET /api/metrics/{model_id}` | Actual stored metrics for one model; 404 for unknown IDs, 503 when unavailable |
| `GET /api/classes` | Alphabetical mapping, sorting guidance and local-rules disclaimer |
| `GET /api/experiments` | Validated training histories, model footprints, stage metadata and benchmark conditions |

Supported models are `custom_cnn`, `mobilenet_v2` and `resnet50`. MobileNetV2
remains the default balanced option. No automatic fallback occurs
when the default model is unavailable. Predictions return `model_id`,
`predicted_class`, `class_index`, `confidence`, all six named `probabilities`,
`sorting_recommendation`, `disclaimer` and `inference_duration_ms`. The duration
covers the eager model call and output materialization, excluding decoding and
resizing; confidence is maximum Softmax probability, not calibrated certainty.

Example requests (use a local JPEG or PNG, not a dataset test image):

```powershell
curl.exe http://127.0.0.1:8000/api/health
curl.exe http://127.0.0.1:8000/api/models
curl.exe http://127.0.0.1:8000/api/classes
curl.exe http://127.0.0.1:8000/api/metrics/mobilenet_v2
curl.exe -X POST http://127.0.0.1:8000/api/predict -F "image=@C:\path\sample.png"
curl.exe -X POST http://127.0.0.1:8000/api/predict -F "image=@C:\path\sample.png" -F "model_id=custom_cnn"
curl.exe -X POST http://127.0.0.1:8000/api/predict -F "image=@C:\path\sample.png" -F "model_id=resnet50"
```

Images must be valid JPEG or PNG bytes; filename and MIME alone are not trusted.
The file limit is **5 MiB** and decoded dimensions are limited to **20 million
pixels**. Multipart requests allow one file, one optional model field and up to
64 KiB of overhead. Bounded in-memory multipart buffers never roll onto disk;
uploaded images are not persisted. Empty/malformed images return 400, unsupported
formats 415, oversized data 413, missing fields 422 and unsupported model IDs 400.

Preprocessing verifies the real format with Pillow, then uses the same TensorFlow
`decode_image(channels=3)` and default bilinear `image.resize` behavior as the
deterministic evaluation pipeline. This includes grayscale/RGBA RGB conversion,
224×224 float32 pixels in [0,255] and a batch dimension. No EXIF rotation or second
normalization is applied. Models run with `training=False`.

Blocking preprocessing and inference run in a worker thread. A non-blocking
semaphore bounds active inference to one request per process by default; busy
capacity returns 429 with `Retry-After: 1`. Sorting guidance is deliberately simple:
**local recycling rules vary, and predictions do not guarantee recyclability**.

Required local artifacts:

- `models/{custom_cnn,mobilenet_v2,resnet50}/best_model.keras`, matching training
  summaries/histories and the transfer-model stage checkpoints.
- `data/processed/class_mapping.json`, matching the six alphabetical classes.
- `reports/evaluation_v2/evaluation_summary.json`, `model_comparison.csv` and all
  three `*_metrics.json` files from that run. No metrics are invented when artifacts
  are missing.

The service validates model shapes/internal normalization and metric schemas,
class mapping, sample counts, checkpoint hashes and evaluation provenance. Metrics
endpoints expose only explicit public metric fields, without internal paths.
Missing/corrupt checkpoints or artifacts degrade readiness; an available model
can still predict when metrics are missing. Artifact state is loaded at startup;
restart the process after replacing artifacts. API errors do not expose paths or
stack traces.

### v1.1.0 artifact compatibility and memory

Experimental data comes from the single configured evaluation directory. There is
no fallback search across v1/v2 directories. Metrics must agree with that run's
summary, checkpoint/test-manifest provenance and comparison CSV, including latency.
Experiments validate training-summary/history hashes, validation selection, stage
order and stage checkpoint provenance. Missing/inconsistent artifacts affect the
relevant model; an available checkpoint can still predict without metrics/history.

The `ECOSORT_EVALUATION_DIR` override is preserved. Using legacy
`reports/evaluation/` is an explicit degraded two-model configuration: health reports
`evaluation_mode: legacy_two_model` and a warning; ResNet50 metrics/history remain
unavailable. Stray v2 files are never combined with that run. The original v1.0.0
artifacts remain untouched.

Each lifespan/worker loads exactly one instance of each available checkpoint with
`compile=False`. ResNet50 preprocessing is registered before deserialization.
Uploaded RGB values stay in [0,255]; each saved model owns its preprocessing.
Repeated service initialization does not duplicate models. Keep one Uvicorn worker
for local use; multiple workers each allocate their own three models. Float32 model
variables alone total roughly 101 MiB; TensorFlow buffers, activations and allocator
caches add memory. **Checkpoint size is disk storage, not runtime RAM consumption.**
The existing semaphore still bounds inference across all three models.

A read-only Windows startup check loaded all three checkpoints and matching v2
metrics/histories without inference or duplicate instances. Process working set
rose from 353.25 MiB before loading to 641.47 MiB afterward. This is one observed
startup footprint, not peak prediction RAM or a portable memory guarantee.

Final live three-model UI and physical-camera verification are separate manual
steps. Earlier camera checks for the original application do not establish
successful ResNet50 physical-camera classification. Academic deliverables and
personal screenshots remain private and outside repository content.

Optional environment configuration (set before starting Uvicorn):

| Variable | Default |
|---|---|
| `ECOSORT_MODEL_DIR` | Repository `models/`, containing each model's subdirectory |
| `ECOSORT_EVALUATION_DIR` | Repository `reports/evaluation_v2/` |
| `ECOSORT_CLASS_MAPPING` | Repository `data/processed/class_mapping.json` |
| `ECOSORT_INFERENCE_CONCURRENCY` | `1` (positive integer, per process) |

Run all tests using `.\.venv\Scripts\python.exe -m pytest -q`. API tests inject
lightweight synthetic models and temporary metric artifacts; preprocessing tests
compare generated images against the existing pipeline. No real held-out images
are used. This is a local development service; multi-worker memory use, production
load behavior and public hosting are not validated.

## React frontend

The `frontend/` application uses React 19, TypeScript 5.9, Vite 8 and Tailwind CSS 4,
with React Router, Lucide icons, Recharts, Motion and self-hosted Inter. Vitest and
Testing Library cover interactions with mocked API responses only in tests. The
checked-in `package-lock.json` pins the dependency graph. Node **24.14.1** and npm
**11.11.0** were used for development; use Node 24 for the commands below.

Install and run in a separate PowerShell terminal from the repository root:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env.local  # optional: edit the API base URL
npm run dev
```

Start the backend in the first terminal, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:5173**. `VITE_API_BASE_URL` defaults to
`http://127.0.0.1:8000`; set it in `frontend/.env.local` before starting Vite to use
another local backend. Do not put secrets in Vite environment variables: these
values are part of the browser bundle. Local environment files, `node_modules/`
and `dist/` are ignored; `.env.example` and `package-lock.json` remain tracked.

Routes:

- `/`: explicit image classification with JPEG/PNG upload, drag/drop, 5 MiB client
  validation, camera capture, replace/remove actions, real model availability and
  a default MobileNetV2 selection. Missing MobileNetV2 never silently selects CNN.
  Results include all six probabilities, confidence, inference duration, sorting
  guidance and a local-rules disclaimer. An explicit comparison action can run the
  same image sequentially through either other available model.
- `/insights`: actual test metrics, per-class tables/F1 charts, raw or row-normalized
  confusion matrices with actual rows/predicted columns, CPU latency, model sizes,
  parameter counts, training durations and real accuracy/loss histories. The
  MobileNetV2 and ResNet50 fine-tuning transitions use actual artifact boundaries.
  Accessible tables accompany plots. No production mock metrics are supplied.
- `/about`: academic context, audited TrashNet distribution and split counts,
  architecture/methodology summaries, limitations and the public GitHub link.

`src/api.ts` is the typed client for health, models, classes, predictions, metrics
and experiments. Multipart predictions use `image` and `model_id` with no manually
set Content-Type. Network failures and HTTP 400/413/415/422/429/503 receive explicit
user messages. Request cancellation plus generation checks discard stale responses
when an image/model changes or a page unmounts; an immediate in-flight guard blocks
duplicate submissions. Object URLs and camera streams are cleaned up. Camera use
requires permission and a secure context (localhost is supported); denied or absent
cameras leave the file picker available.

The UI has responsive navigation, persistent light/dark themes, keyboard focus
states and reduced-motion support. Charts disable animation; page transitions
respect the system preference. Confidence is maximum Softmax probability rather
than guaranteed correctness. The frontend does not retrain models or alter artifacts.

### Read-only experiments API

`GET /api/experiments` extends the backend without changing the existing endpoints.
At startup, it binds each training summary, history CSV and selected checkpoint to
the SHA-256 hashes in `evaluation_summary.json`. It also checks class mapping,
training manifest provenance, epoch/stage order, finite history values, best-epoch
agreement and model metadata consistency. Public fields include model ID,
parameters, checkpoint bytes (disk storage), training duration/sample counts and batch size, selected stage,
best epoch, validation metrics, stage trainable counts where recorded, and
accuracy/loss/learning-rate history with cumulative and stage-local epochs.
Benchmark settings are exposed through a fixed public field list.

The response contains `status`, `models`, `unavailable_models`, safe `errors` and
`benchmark`. It returns 200 with `ok` or `degraded` when at least one experiment is
valid, and 503 with `unavailable` when none are available. Missing or inconsistent
histories produce explicit unavailable states in Insights; values are never
estimated. Internal paths, arbitrary file access and uploaded images are not
exposed. Restart the backend after updating local artifacts.

Frontend verification (inside `frontend/`):

```powershell
npm run lint
npm run typecheck
npm run test
npm run build
npm run preview
```

The preview command serves the production build locally on port 5173. Vite handles
the three routes in development/preview; a future static host would need a history
fallback to `index.html`. Local browser checks do not replace full assistive
technology, device-camera or production load testing. No public deployment is
configured.


## Final functional verification

- 114 Python automated tests passed.
- 32 frontend automated tests passed.
- Production-preview integration verified.
- Physical webcam capture and classification successfully verified.
- MobileNetV2 correctly classified a captured glass image with
  65.5% Softmax confidence and 545.3 ms inference latency.
- Simulated camera lifecycle and resource cleanup tests passed.
- Full assistive-technology testing remains outside the verified scope.

The physical-camera result is an individual functional test,
not an additional scientific evaluation.

## Project completion

The technical implementation and academic deliverables are complete.
Academic documents are maintained separately from this public repository.

The application is intended for local academic demonstration.
Public deployment remains outside the current scope.

### ResNet50 experimental training results

Full CPU training completed successfully on December 7, 2026.

| Metric | Result |
|---|---:|
| Total parameters | 23,850,758 |
| Batch size | 16 |
| Training samples | 1,767 |
| Validation samples | 381 |
| Stage 1 epochs completed | 10 |
| Stage 2 epochs completed | 5 |
| Selected stage | Stage 2 |
| Best epoch within selected stage | 2 |
| Validation accuracy | 90.55% |
| Validation loss | 0.3095 |
| Total training duration | 1,219.84 seconds |
| Selected checkpoint size | 203.72 MiB |

The selected checkpoint minimizes validation loss across both
training stages. The held-out test evaluation is documented in the three-model experimental evaluation section.

Checkpoint loading and single-image inference were verified
in a separate Python process.

ResNet50 used batch size 16 instead of 32 to reduce memory pressure.

## Three-model experimental evaluation

Completed on December 7, 2026, using the same 379 held-out test
images and unchanged training checkpoints.

| Metric | Custom CNN | MobileNetV2 | ResNet50 |
|---|---:|---:|---:|
| Test accuracy (%) | 70.18 | 84.70 | 88.13 |
| Macro precision (%) | 68.72 | 83.09 | 86.41 |
| Macro recall (%) | 69.74 | 81.39 | 86.68 |
| Macro F1 (%) | 67.31 | 81.83 | 86.37 |
| Weighted F1 (%) | 70.59 | 84.44 | 88.12 |
| Test loss | 0.7940 | 0.5371 | 0.3932 |
| Correct predictions | 266 | 321 | 334 |
| Parameters | 115686 | 2422726 | 23850758 |
| Checkpoint size (MiB) | 1.41 | 22.60 | 203.72 |
| Training duration (s) | 1036.23 | 730.52 | 1219.84 |
| Training batch size | 32 | 32 | 16 |
| Mean inference latency (ms) | 17.61 | 107.30 | 192.80 |
| Median inference latency (ms) | 16.82 | 106.88 | 191.82 |
| P95 inference latency (ms) | 22.56 | 111.36 | 198.12 |

ResNet50 achieved the highest test accuracy and macro F1.
MobileNetV2 remains the existing default application candidate.
Custom CNN achieved the lowest inference latency.

The benchmark uses CPU inference with batch size 1, five warmup
iterations and 30 measured repetitions. Loading, decoding and
resizing are excluded from the inference measurements.

Checkpoint sizes measure disk storage, not runtime memory.
ResNet50 used a smaller training batch size because of memory
constraints, so training conditions are not completely identical.

The original two-model artifacts remain preserved. The new
evaluation artifacts are stored in reports/evaluation_v2/ and
reports/figures_v2/.

No model was retrained or selected using held-out test results.
