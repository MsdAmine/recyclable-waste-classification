# EcoSort AI — Recyclable Waste Classification

EcoSort AI is an academic Deep Learning project exploring automatic classification
of recyclable waste images using the TrashNet dataset. The planned comparison is
between a Custom CNN and transfer learning with MobileNetV2, with a future Streamlit
interface for image classification.

## Academic context

Subject 27: **Détection et classification automatique des déchets recyclables**.
The initial application will classify images; object detection and localization
are not implemented.

## Objectives

- Prepare reproducible training, validation, and test splits without data leakage.
- Compare a Custom CNN with MobileNetV2 using accessible hardware.
- Evaluate accuracy, precision, recall, and F1-score, with confusion matrices and
  training curves.
- Provide an image classification interface and document model limitations.

Future experiments will use fixed random seeds, apply augmentation only to training
data, and keep preprocessing consistent between training and inference. Test data
will remain separate from training and model selection.

## Planned technologies

Python 3.11.9, TensorFlow with its integrated `tf.keras` API, NumPy, Pandas,
Matplotlib, Seaborn, Scikit-learn, Pillow, Streamlit, JupyterLab, and Pytest.
Exact direct dependency versions are pinned in `requirements.txt`.
TensorFlow is configured for native Windows CPU use; no GPU is required.

## Project structure

```text
data/
  raw/             # Downloaded data (ignored; not acquired yet)
  processed/       # Prepared data and splits (ignored)
notebooks/         # Future exploration and experiments
src/
  __init__.py
  data/            # Future data preparation code
  models/          # Future model architecture code
  training/        # Future training code
  evaluation/      # Future metrics and visualization code
  inference/       # Future prediction code
app/               # Future Streamlit application
models/            # Generated model artifacts (ignored)
tests/             # Environment smoke tests
reports/
  figures/         # Generated figures (ignored)
docs/              # Project documentation
requirements.txt   # Pinned direct dependencies
```

Python packages contain `__init__.py`; other empty directories contain `.gitkeep`.
The root `models/` directory stores artifacts, while `src/models/` will contain
Python source code. Virtual environments, datasets, model outputs, and generated
figures must stay out of Git. Directory placeholders remain eligible for tracking.

## Windows environment setup

Use **64-bit Python 3.11.9** on Windows and PowerShell from the repository root.
Native Windows TensorFlow also requires the Microsoft Visual C++ Redistributable
for Visual Studio 2015–2022 (x64); see the
[TensorFlow installation prerequisites](https://www.tensorflow.org/install/pip).
No CUDA installation is needed.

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
```

Activation is optional; all commands here work without activating the environment
or changing PowerShell's execution policy. Use `tf.keras` in project code; Keras
is installed transitively by TensorFlow and is not a separate direct requirement.
The pins cover direct dependencies, not a complete transitive lockfile.

## Tests and environment verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('CPUs:', tf.config.list_physical_devices('CPU')); print('GPUs:', tf.config.list_physical_devices('GPU'))"
.\.venv\Scripts\python.exe -m jupyterlab --version
.\.venv\Scripts\python.exe -m streamlit --version
```

The smoke tests import all ten required libraries, verify an exact CPU tensor
operation, instantiate a tiny `tf.keras` CNN and run a synthetic forward pass, and
enumerate devices. They use seed `42` for model initialization and require no
dataset, training, saved models, or running application. At least one CPU must be
visible; an empty GPU list is expected and accepted for this Windows CPU setup.

## Current development status

Issue #1 initializes the project structure, Python environment, dependency pins,
and environment tests. No dataset has been downloaded, no classification models
have been implemented or trained, no experimental metrics are available, and the
Streamlit application has not been implemented. Classification quality and
real-world generalization have not been assessed.
