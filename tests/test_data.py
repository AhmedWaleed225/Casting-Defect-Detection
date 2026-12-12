import hashlib
from pathlib import Path

import pandas as pd
import pytest
from src.data import DATA_DIR, SPLITS_DIR, build_df_from_dir, create_splits


def _load_or_create_splits():
    train_csv = SPLITS_DIR / "train.csv"
    val_csv = SPLITS_DIR / "val.csv"
    if not (train_csv.exists() and val_csv.exists()):
        create_splits()
    return pd.read_csv(train_csv), pd.read_csv(val_csv)


def test_train_and_val_do_not_overlap():
    train_df, val_df = _load_or_create_splits()
    train_files = set(train_df["filepath"])
    val_files = set(val_df["filepath"])

    assert len(train_files & val_files) == 0, "Train and val splits share overlapping files!"


def test_no_test_filenames_in_train_or_val():
    train_df, val_df = _load_or_create_splits()
    test_df = build_df_from_dir(DATA_DIR / "test")

    train_names = {Path(p).name for p in train_df["filepath"]}
    val_names = {Path(p).name for p in val_df["filepath"]}
    test_names = {Path(p).name for p in test_df["filepath"]}

    assert len(train_names & test_names) == 0, "Test filenames leaked into train split!"
    assert len(val_names & test_names) == 0, "Test filenames leaked into val split!"


def test_stratified_defect_share_within_one_percentage_point():
    train_df, val_df = _load_or_create_splits()
    train_defect_pct = train_df["label"].mean() * 100
    val_defect_pct = val_df["label"].mean() * 100

    assert abs(train_defect_pct - val_defect_pct) < 1.0, (
        f"Defect share gap too large: train={train_defect_pct:.2f}%, val={val_defect_pct:.2f}%"
    )


def _md5(path) -> str:
    """Fingerprint of a file's exact bytes: identical files give identical hashes."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


@pytest.mark.xfail(
    reason="Known dataset flaw: 64 official test images are byte-identical copies of train images",
    strict=True,
)
def test_no_test_image_content_in_train_or_val():
    train_df, val_df = _load_or_create_splits()
    test_df = build_df_from_dir(DATA_DIR / "test")

    pool_hashes = {_md5(p) for p in pd.concat([train_df, val_df])["filepath"]}
    leaked = [p for p in test_df["filepath"] if _md5(p) in pool_hashes]

    assert len(leaked) == 0, f"{len(leaked)} test images are byte-identical to train/val images"
