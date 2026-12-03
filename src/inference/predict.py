"""Framework-independent validation and prediction for raw RGB uploads."""

import io
import time
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

from src.data.prepare import CLASS_MAPPING


MAX_UPLOAD_BYTES = 5 * 1024**2
MAX_IMAGE_PIXELS = 20_000_000
DISCLAIMER = "Local recycling rules vary. Predictions do not guarantee recyclability."
RECOMMENDATIONS = {
    "cardboard": "Flatten clean, dry cardboard; check local collection rules.",
    "glass": "Empty glass containers and check local rules for container glass.",
    "metal": "Empty metal containers and check local metal collection rules.",
    "paper": "Keep paper clean and dry; check rules for coated or soiled paper.",
    "plastic": "Check the packaging type and local accepted-plastics list.",
    "trash": "Check local disposal guidance; do not assume this belongs in recycling.",
}


class ImageInputError(ValueError):
    def __init__(self, message, kind="invalid"):
        super().__init__(message)
        self.kind = kind


class InvalidPredictionError(RuntimeError):
    pass


def preprocess_image(data):
    """Validate with Pillow, then use the exact TensorFlow evaluation decoding."""
    if not data:
        raise ImageInputError("The image is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageInputError("Image exceeds the 5 MiB limit.", "too_large")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ImageInputError("Only JPEG and PNG images are supported.", "unsupported")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ImageInputError("Image exceeds the 20 million pixel limit.", "too_large")
                image.verify()
        image = tf.io.decode_image(data, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(tf.cast(image, tf.float32), (224, 224))
        return tf.expand_dims(image, 0)
    except ImageInputError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ImageInputError("Image exceeds the decoded size limit.", "too_large") from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, tf.errors.OpError) as error:
        raise ImageInputError("The image is malformed or cannot be decoded.") from error


def validate_probabilities(values):
    try:
        values = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise InvalidPredictionError("Model produced invalid class probabilities.") from error
    if (values.shape != (1, 6) or not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values > 1) or not np.allclose(values.sum(axis=1), 1, atol=1e-5)):
        raise InvalidPredictionError("Model produced invalid class probabilities.")
    return values[0]


def predict_image(model, data):
    batch = preprocess_image(data)
    started = time.perf_counter()
    output = np.asarray(model(batch, training=False))
    duration = (time.perf_counter() - started) * 1000
    values = validate_probabilities(output)
    index = int(values.argmax())
    name = list(CLASS_MAPPING)[index]
    return {
        "predicted_class": name, "class_index": index, "confidence": float(values[index]),
        "probabilities": {label: float(values[i]) for label, i in CLASS_MAPPING.items()},
        "sorting_recommendation": RECOMMENDATIONS[name], "disclaimer": DISCLAIMER,
        "inference_duration_ms": duration,
    }
