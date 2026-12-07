"""ResNet50 transfer learning with serialized ImageNet preprocessing."""

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="EcoSort")
class ResNet50Preprocessing(tf.keras.layers.Layer):
    """Convert raw float32 RGB to BGR and subtract ImageNet channel means."""

    def call(self, inputs):
        return tf.keras.applications.resnet50.preprocess_input(
            inputs, data_format="channels_last",
        )


def build_resnet50(weights="imagenet"):
    """Build a frozen ResNet50; weights=None keeps synthetic tests offline."""
    inputs = tf.keras.Input(shape=(224, 224, 3), dtype="float32", name="rgb_image")
    preprocessed = ResNet50Preprocessing(name="resnet50_preprocessing")(inputs)
    backbone = tf.keras.applications.ResNet50(
        input_shape=(224, 224, 3), include_top=False, weights=weights, name="backbone",
    )
    backbone.trainable = False
    # Inference-mode BatchNormalization still permits gradients through unfrozen
    # convolution weights during fine-tuning.
    features = backbone(preprocessed, training=False)
    head = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(features)
    head = tf.keras.layers.Dense(128, activation="relu", name="dense")(head)
    head = tf.keras.layers.Dropout(0.3, name="dropout")(head)
    outputs = tf.keras.layers.Dense(6, activation="softmax", name="probabilities")(head)
    return tf.keras.Model(inputs, outputs, name="resnet50")


def configure_fine_tuning(model, fine_tune_layers=30):
    """Unfreeze the last N backbone layers, keeping all BatchNormalization frozen."""
    backbone = model.get_layer("backbone")
    if not 1 <= fine_tune_layers <= len(backbone.layers):
        raise ValueError(f"fine_tune_layers must be between 1 and {len(backbone.layers)}")
    backbone.trainable = True
    boundary = len(backbone.layers) - fine_tune_layers
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= boundary and not isinstance(layer, tf.keras.layers.BatchNormalization)
    return model
