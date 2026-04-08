"""
Load extracted features from ``outputs/features/`` for modelling.

Prefer importing ``load_features`` from ``src.loader`` directly; this module is a thin alias
so older paths keep working.
"""

from __future__ import annotations

import numpy as np


def load_features_array(feature_dir: str = "outputs/features"):
    """Return (log_mel_or_spectrogram, mfcc, labels) as NumPy arrays."""
    from src.loader import load_features

    return load_features(feature_dir)


def load_mel_labels(feature_dir: str = "outputs/features") -> tuple[np.ndarray, np.ndarray]:
    """Convenience for CNN / mel-only experiments."""
    mel, _, y = load_features_array(feature_dir)
    return mel, y
