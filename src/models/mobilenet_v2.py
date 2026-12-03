"""MobileNetV2 with serialized RGB normalization and a six-class head."""

import tensorflow as tf


def build_mobilenet_v2(weights="imagenet"):
    """Build a frozen ImageNet backbone; use weights=None for offline tests."""
    inputs = tf.keras.Input(shape=(224, 224, 3), name="rgb_image")
    normalized = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1, name="rescaling")(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, alpha=1.0,
        weights=weights, name="backbone",
    )
    backbone.trainable = False
    # Keep BatchNormalization inference behavior even when convolution weights
    # are unfrozen. training=False still allows gradients through those weights.
    features = backbone(normalized, training=False)
    head = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(features)
    head = tf.keras.layers.Dense(128, activation="relu", name="dense")(head)
    head = tf.keras.layers.Dropout(0.3, name="dropout")(head)
    outputs = tf.keras.layers.Dense(6, activation="softmax", name="probabilities")(head)
    return tf.keras.Model(inputs, outputs, name="mobilenet_v2")


def configure_fine_tuning(model, fine_tune_layers=30):
    """Unfreeze the last N backbone layers except every BatchNormalization."""
    backbone = model.get_layer("backbone")
    if not 1 <= fine_tune_layers <= len(backbone.layers):
        raise ValueError(f"fine_tune_layers must be between 1 and {len(backbone.layers)}")
    backbone.trainable = True
    boundary = len(backbone.layers) - fine_tune_layers
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= boundary and not isinstance(layer, tf.keras.layers.BatchNormalization)
    return model
