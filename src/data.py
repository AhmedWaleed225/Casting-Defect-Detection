from pathlib import Path
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data/raw/casting_data")
SPLITS_DIR = Path("splits")

# Binary label mapping: defective = 1, ok = 0
LABEL_MAP = {"def_front": 1, "ok_front": 0}


def build_df_from_dir(folder: Path) -> pd.DataFrame:
    """Scan a split directory (train/ or test/) and return DataFrame(filepath, label)."""
    if not folder.exists():
        raise FileNotFoundError(f"Directory not found: {folder.resolve()}")

    records = []
    valid_exts = {".jpeg", ".jpg", ".png"}
    for class_name, label in LABEL_MAP.items():
        class_dir = folder / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class folder not found: {class_dir.resolve()}")

        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in valid_exts:
                # Store POSIX-style relative paths so splits/ CSVs work across Windows/Linux
                records.append({
                    "filepath": img_path.as_posix(),
                    "label": label,
                })

    if not records:
        raise ValueError(f"No images found inside {folder.resolve()}")

    return pd.DataFrame(records)


def create_splits(
    train_dir: Path = DATA_DIR / "train",
    splits_dir: Path = SPLITS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified 80/20 split from train/ and save to splits/train.csv and splits/val.csv."""
    full_train_df = build_df_from_dir(train_dir)

    train_df, val_df = train_test_split(
        full_train_df,
        test_size=test_size,
        stratify=full_train_df["label"],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)

    print(
        f"Saved splits: train={len(train_df)} ({train_df['label'].mean():.2%} defects), "
        f"val={len(val_df)} ({val_df['label'].mean():.2%} defects)"
    )
    return train_df, val_df


def build_augmentation_layer() -> tf.keras.Sequential:
    """Training-only augmentation layer suited for top-view circular metal impellers."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.25),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )


def make_dataset(
    df: pd.DataFrame,
    img_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    is_training: bool = False,
    base_dir: Path = Path("."),
) -> tf.data.Dataset:
    """Build a cached, prefetched tf.data.Dataset with augmentation applied to training only."""
    filepaths = [str(base_dir / p) for p in df["filepath"]]
    labels = df["label"].astype("float32").values

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))

    def load_and_resize(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.io.decode_jpeg(img_bytes, channels=3)
        img = tf.image.resize(img, img_size)
        # Store as uint8 (0-255) so the RAM cache is 4x smaller than float32
        img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
        return img, label

    ds = ds.map(load_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache()
    # Back to float32 after the cache: models and augmentation layers expect floats
    ds = ds.map(lambda img, label: (tf.cast(img, tf.float32), label),
                num_parallel_calls=tf.data.AUTOTUNE)

    if is_training:
        aug_layer = build_augmentation_layer()
        ds = ds.shuffle(buffer_size=len(df), seed=42, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size)
        ds = ds.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.batch(batch_size)

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


if __name__ == "__main__":
    create_splits()
