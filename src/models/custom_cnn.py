"""Baseline CNN accepting unnormalized RGB images in [0, 255]."""

import tensorflow as tf


def build_custom_cnn():
    """Build the six-class baseline, including normalization for saved inference."""
    layers = [
        tf.keras.layers.Input(shape=(224, 224, 3), name="rgb_image"),
        tf.keras.layers.Rescaling(1.0 / 255.0, name="rescaling"),
    ]
    for index, filters in enumerate((16, 32, 64, 128), start=1):
        layers.extend([
            tf.keras.layers.Conv2D(filters, 3, padding="same", name=f"conv_{index}"),
            tf.keras.layers.BatchNormalization(name=f"batch_norm_{index}"),
            tf.keras.layers.ReLU(name=f"relu_{index}"),
            tf.keras.layers.MaxPooling2D(name=f"pool_{index}"),
        ])
    layers.extend([
        tf.keras.layers.GlobalAveragePooling2D(name="global_pool"),
        tf.keras.layers.Dense(128, activation="relu", name="dense"),
        tf.keras.layers.Dropout(0.3, name="dropout"),
        tf.keras.layers.Dense(6, activation="softmax", name="probabilities"),
    ])
    return tf.keras.Sequential(layers, name="custom_cnn")
