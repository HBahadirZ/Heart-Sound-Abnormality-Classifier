"""
loader.py  –  Standardised data loading & splitting for HSAC
=============================================================
Provides a single source of truth for how the dataset is split so that
every team member's experiments are directly comparable.

Splitting strategy
------------------
* **Stratified K-Fold** (default k=5) for final reported numbers.
* A convenience **single stratified split** (80/20) for quick debugging.
* Unsure / unlabelled samples (if any) are **excluded** from evaluation
  but can optionally be kept for semi-supervised pre-training.

Usage
-----
    from src.loader import load_features, stratified_split, stratified_kfold

    X_mel, X_mfcc, y = load_features()
    # X_mel, X_mfcc, y, ids = load_features(return_record_ids=True)
    X_train, X_val, y_train, y_val = stratified_split(X_mel, y)
    # or
    for fold, (train_idx, val_idx) in enumerate(stratified_kfold(y, k=5)):
        ...
"""

import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split


# ------------------------------------------------------------------
# Config – paths mirror feature_extraction.py output
# ------------------------------------------------------------------
FEATURE_DIR = "outputs/features"
RANDOM_SEED = 42


def load_features(feature_dir=FEATURE_DIR, return_record_ids=False):
    """Load pre-extracted features saved by feature_extraction.py.

    Log-mel tensors are stored as either ``log_mels.npy`` or ``spectrograms.npy``
    (same array shape). Optional ``record_ids.npy`` (aligned with raw labels
    before filtering) supplies PhysioNet recording stems for error analysis.

    Returns
    -------
    log_mels : ndarray, shape (N, 1, 128, 313) — log-mel spectrograms
    mfccs    : ndarray, shape (N, 40, 313)      — MFCCs
    labels   : ndarray, shape (N,)               — {1, -1}
    record_ids : ndarray of str (only if *return_record_ids* is True)
    """
    feature_dir = Path(feature_dir)
    mel_path = feature_dir / "log_mels.npy"
    spec_path = feature_dir / "spectrograms.npy"
    if mel_path.exists():
        log_mels = np.load(mel_path)
    elif spec_path.exists():
        log_mels = np.load(spec_path)
    else:
        raise FileNotFoundError(
            f"Expected {mel_path} or {spec_path} (run feature extraction first)."
        )

    mfccs = np.load(feature_dir / "mfccs.npy")
    labels = np.load(feature_dir / "labels.npy")

    rid_path = feature_dir / "record_ids.npy"
    if rid_path.exists():
        record_ids = np.load(rid_path, allow_pickle=True).astype(str)
    else:
        record_ids = np.array([str(i) for i in range(len(labels))], dtype=object)

    if len(record_ids) != len(labels):
        raise ValueError("record_ids.npy length must match labels.npy")

    # Safety: drop any samples whose label is not in {1, -1}
    # (handles the PhysioNet "unsure" category if present)
    valid = np.isin(labels, [1, -1])
    if not valid.all():
        n_drop = (~valid).sum()
        print(f"[loader] Dropping {n_drop} samples with unsupported labels.")
        log_mels = log_mels[valid]
        mfccs = mfccs[valid]
        labels = labels[valid]
        record_ids = record_ids[valid]

    print(f"[loader] Loaded {len(labels)} samples  "
          f"(Normal={np.sum(labels==1)}, Abnormal={np.sum(labels==-1)})")

    if return_record_ids:
        return log_mels, mfccs, labels, np.asarray(record_ids, dtype=str)
    return log_mels, mfccs, labels


def stratified_split(X, y, val_ratio=0.2, seed=RANDOM_SEED):
    """Single stratified train/val split (for quick experiments).

    Returns
    -------
    X_train, X_val, y_train, y_val
    """
    return train_test_split(
        X, y,
        test_size=val_ratio,
        stratify=y,
        random_state=seed,
    )


def stratified_kfold(y, k=5, seed=RANDOM_SEED):
    """Generator yielding (train_indices, val_indices) for each fold.

    Usage
    -----
        for fold, (tr, va) in enumerate(stratified_kfold(y)):
            X_tr, X_va = X[tr], X[va]
            ...
    """
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for train_idx, val_idx in skf.split(np.zeros(len(y)), y):
        yield train_idx, val_idx
