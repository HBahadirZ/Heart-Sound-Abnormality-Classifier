"""Shared fixtures for pipeline tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def tiny_training_dir(tmp_path: Path) -> Path:
    """Minimal training-a layout: REFERENCE.csv + one mono .wav at 2000 Hz."""
    split_dir = tmp_path / "training-a"
    split_dir.mkdir(parents=True)

    sr = 2000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = 0.1 * np.sin(2 * np.pi * 80 * t).astype(np.float32)
    wav_path = split_dir / "x0001.wav"
    sf.write(str(wav_path), tone, sr, subtype="PCM_16")

    (split_dir / "REFERENCE.csv").write_text("x0001,-1\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def stereo_wav_path(tmp_path: Path) -> Path:
    """Short stereo clip; data_loader should average to mono."""
    sr = 2000
    n = 4000
    left = np.linspace(-0.2, 0.2, n, dtype=np.float32)
    right = np.linspace(0.2, -0.2, n, dtype=np.float32)
    stereo = np.column_stack([left, right])
    path = tmp_path / "stereo.wav"
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


@pytest.fixture
def physionet_training_a() -> Path | None:
    """Return data/training-a if it contains at least one .wav (after download)."""
    root = Path(__file__).resolve().parents[1] / "data" / "training-a"
    if not root.is_dir():
        return None
    wavs = list(root.glob("*.wav"))
    if not wavs:
        return None
    ref = root / "REFERENCE.csv"
    if not ref.is_file():
        return None
    return root
