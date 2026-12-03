"""Environment smoke tests; no dataset, training, or saved artifacts required."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "tensorflow",
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "sklearn",
        "PIL",
        "fastapi",
        "uvicorn",
        "pydantic",
        "python_multipart",
        "httpx",
        "jupyterlab",
        "pytest",
    ],
)
def test_required_library_import(module_name):
    importlib.import_module(module_name)


def test_tensorflow_cpu_operation():
    import tensorflow as tf

    with tf.device("/CPU:0"):
        result = tf.reduce_sum(tf.constant([1, 2, 3], dtype=tf.int32))

    assert result.numpy() == 6
    assert "CPU:0" in result.device


def test_keras_minimal_cnn_forward_pass():
    import numpy as np
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    try:
        with tf.device("/CPU:0"):
            model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input(shape=(8, 8, 3)),
                    tf.keras.layers.Conv2D(2, kernel_size=3, activation="relu"),
                    tf.keras.layers.GlobalAveragePooling2D(),
                    tf.keras.layers.Dense(6),
                ]
            )
            output = model(tf.ones((1, 8, 8, 3)), training=False)

        assert output.shape == (1, 6)
        assert np.isfinite(output.numpy()).all()
    finally:
        tf.keras.backend.clear_session()


def test_tensorflow_device_discovery():
    import tensorflow as tf

    cpus = tf.config.list_physical_devices("CPU")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"CPUs: {cpus}")
    print(f"GPUs: {gpus}")
    assert cpus, "At least one CPU must be available"
    assert all(device.device_type == "GPU" for device in gpus)
