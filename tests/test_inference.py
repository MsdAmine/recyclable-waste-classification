"""Preprocessing checks use generated images, never real held-out data."""

import io

import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from src.data.pipeline import build_dataset
from src.data.prepare import CLASS_MAPPING
from src.inference.predict import ImageInputError, InvalidPredictionError, preprocess_image, validate_probabilities


def image_bytes(mode="RGB", image_format="PNG", size=(17, 11)):
    array = np.random.default_rng(42).integers(0, 256, (size[1], size[0], len(mode)), dtype=np.uint8)
    image = Image.fromarray(array[:, :, 0] if mode == "L" else array, mode=mode)
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize("mode,image_format", [("RGB", "JPEG"), ("RGB", "PNG"), ("L", "PNG"), ("RGBA", "PNG")])
def test_preprocessing_matches_dataset_pipeline(tmp_path, mode, image_format):
    import json
    payload = image_bytes(mode, image_format)
    root = tmp_path / "images"
    (root / "cardboard").mkdir(parents=True)
    (root / "cardboard/image").write_bytes(payload)
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "class_mapping.json").write_text(json.dumps(CLASS_MAPPING))
    (processed / "test.csv").write_text("path,class_name,class_index\ncardboard/image,cardboard,0\n")
    expected, _ = next(iter(build_dataset("test", processed, root, batch_size=32, augment=False)))
    actual = preprocess_image(payload)
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    assert actual.shape == (1, 224, 224, 3) and actual.dtype == tf.float32
    assert 0 <= float(tf.reduce_min(actual)) <= float(tf.reduce_max(actual)) <= 255
    assert float(tf.reduce_max(actual)) > 1


@pytest.mark.parametrize("values", [np.zeros((1, 5)), np.ones((1, 6)), np.full((1, 6), np.nan),
                                     [[-.1, 1.1, 0, 0, 0, 0]], "invalid"])
def test_invalid_probability_outputs(values):
    with pytest.raises(InvalidPredictionError):
        validate_probabilities(values)


@pytest.mark.parametrize("payload", [b"", b"bad", image_bytes()[:24]])
def test_malformed_images(payload):
    with pytest.raises(ImageInputError):
        preprocess_image(payload)


def test_rejects_unsupported_and_oversized_images():
    with pytest.raises(ImageInputError) as unsupported:
        preprocess_image(image_bytes(image_format="BMP"))
    assert unsupported.value.kind == "unsupported"
    with pytest.raises(ImageInputError) as large_file:
        preprocess_image(b"a" * (5 * 1024**2 + 1))
    assert large_file.value.kind == "too_large"
    # A highly compressible generated PNG exceeds the pixel limit without a big upload.
    buffer = io.BytesIO()
    Image.new("RGB", (5000, 4001)).save(buffer, format="PNG")
    with pytest.raises(ImageInputError) as large_image:
        preprocess_image(buffer.getvalue())
    assert large_image.value.kind == "too_large"
