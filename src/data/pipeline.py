"""Reusable RGB tf.data pipelines; normalization belongs in future models."""

import argparse
import csv
import json
from pathlib import Path

import tensorflow as tf

from src.data.download import PROJECT_ROOT
from src.data.prepare import CLASS_MAPPING, SEED


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def build_dataset(split, processed_dir=PROJECT_ROOT / "data/processed",
                  dataset_dir=PROJECT_ROOT / "data/raw/dataset-resized",
                  batch_size=BATCH_SIZE, seed=SEED, augment=True):
    """Return (float32 images in [0,255], int32 labels); augment only train.

    Rotation is at most 18 degrees; zoom is within 10 percent. Validation/test
    preserve manifest order. Training reshuffles between epochs with a fixed seed.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {split}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    processed_dir, dataset_dir = Path(processed_dir), Path(dataset_dir).resolve()
    mapping = json.loads((processed_dir / "class_mapping.json").read_text(encoding="utf-8"))
    if mapping != CLASS_MAPPING:
        raise ValueError("Class mapping must use the six alphabetical TrashNet classes")
    with (processed_dir / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty manifest: {split}")
    paths, labels = [], []
    for row in rows:
        path = (dataset_dir / row["path"]).resolve()
        if not path.is_relative_to(dataset_dir) or not path.is_file():
            raise ValueError(f"Invalid image path: {row['path']}")
        label = int(row["class_index"])
        if mapping.get(row["class_name"]) != label:
            raise ValueError(f"Manifest label disagrees with mapping: {row['path']}")
        paths.append(str(path))
        labels.append(label)
    dataset = tf.data.Dataset.from_tensor_slices((paths, tf.constant(labels, dtype=tf.int32)))
    options = tf.data.Options()
    options.experimental_deterministic = True
    dataset = dataset.with_options(options)
    if split == "train":
        dataset = dataset.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(tf.cast(image, tf.float32), IMAGE_SIZE)
        return image, label

    dataset = dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    if split == "train" and augment:
        layers = [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.05, fill_mode="reflect", seed=seed + 1),
            tf.keras.layers.RandomZoom(0.1, 0.1, fill_mode="reflect", seed=seed + 2),
        ]

        def augment_batch(images, labels):
            for layer in layers:
                images = layer(images, training=True)
            return tf.clip_by_value(images, 0.0, 255.0), labels

        # Serialize seeded augmentation to keep random draws reproducible.
        dataset = dataset.map(augment_batch, num_parallel_calls=1, deterministic=True)
    return dataset.prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description="Decode and verify all three prepared splits")
    parser.parse_args()
    for split in ("train", "validation", "test"):
        count, minimum, maximum = 0, 255.0, 0.0
        for images, labels in build_dataset(split):
            tf.debugging.assert_shapes([(images, (None, 224, 224, 3)), (labels, (None,))])
            tf.debugging.assert_all_finite(images, "Non-finite image values")
            tf.debugging.assert_greater_equal(images, 0.0)
            tf.debugging.assert_less_equal(images, 255.0)
            count += int(tf.shape(images)[0])
            minimum = min(minimum, float(tf.reduce_min(images)))
            maximum = max(maximum, float(tf.reduce_max(images)))
        print(f"{split}: {count} images, shape=(batch,224,224,3), range=[{minimum}, {maximum}]")


if __name__ == "__main__":
    main()
