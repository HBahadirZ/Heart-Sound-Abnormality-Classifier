"""
Test scenarios for preprocessing and metadata (see also integration tests).

Scenarios covered:
  - REFERENCE.csv parsing and label mapping (normal / abnormal / unsure)
  - Mono load, stereo->mono, NaN sanitization
  - Band-pass + normalization produce finite, bounded-ish signals
  - Discovery and manifest writing against a temp dataset layout
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import data_loader as dl


def test_load_label_lookup_maps_ints(tmp_path: Path) -> None:
    ref = tmp_path / "REFERENCE.csv"
    ref.write_text("foo,1\nbar,-1\nbaz,0\n", encoding="utf-8")
    lut = dl.load_label_lookup(ref)
    assert lut == {"foo": "abnormal", "bar": "normal", "baz": "unsure"}


def test_discover_skips_validation_copies(tiny_training_dir: Path) -> None:
    val = tiny_training_dir / "validation"
    val.mkdir()
    shutil.copy(tiny_training_dir / "training-a" / "x0001.wav", val / "x0001.wav")
    found = dl.discover_wav_files(tiny_training_dir)
    assert found == [tiny_training_dir / "training-a" / "x0001.wav"]


def test_preprocess_signal_finite_and_dc_removed() -> None:
    sr = 2000
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(8000).astype(np.float32) + 5.0).astype(np.float32)
    y = dl.preprocess_signal(x, sr)
    assert np.all(np.isfinite(y))
    assert abs(float(y.mean())) < 0.05
    peak = float(np.max(np.abs(y)))
    assert peak <= 1.0 + 1e-5


def test_load_audio_stereo_to_mono(stereo_wav_path: Path) -> None:
    out = dl.load_audio(stereo_wav_path)
    assert out is not None
    sig, sr = out
    assert sig.ndim == 1
    assert sr == 2000


def test_load_audio_replaces_non_finite(tmp_path: Path) -> None:
    sr = 2000
    x = np.array([0.1, np.nan, np.inf, -np.inf, 0.2], dtype=np.float32)
    path = tmp_path / "bad.wav"
    sf.write(str(path), x, sr, subtype="PCM_32")
    out = dl.load_audio(path)
    assert out is not None
    sig, _ = out
    assert np.all(np.isfinite(sig))


def test_load_and_preprocess_unknown_label(tmp_path: Path, tiny_training_dir: Path) -> None:
    wav = tiny_training_dir / "training-a" / "x0001.wav"
    out = dl.load_and_preprocess(wav, label_lookup={})
    assert out is not None
    _, _, meta = out
    assert meta["recording_id"] == "x0001"
    assert meta["label"] == "unknown"


def test_run_preprocessing_writes_manifest(monkeypatch: pytest.MonkeyPatch, tiny_training_dir: Path) -> None:
    processed = tiny_training_dir / "processed"
    manifest = tiny_training_dir / "manifest.csv"

    monkeypatch.setattr(dl, "DATASET_ROOT", tiny_training_dir)
    monkeypatch.setattr(dl, "PROCESSED_DIR", processed)
    monkeypatch.setattr(dl, "MANIFEST_CSV", manifest)

    dl.run_preprocessing()

    assert manifest.is_file()
    df = pd.read_csv(manifest)
    assert list(df.columns) == ["recording_id", "label", "duration_sec"]
    assert df.iloc[0]["recording_id"] == "x0001"
    assert df.iloc[0]["label"] == "normal"
    assert (processed / "x0001.npy").is_file()
    arr = np.load(processed / "x0001.npy")
    assert arr.dtype == np.float32
    assert np.all(np.isfinite(arr))


@pytest.mark.integration
def test_physionet_sample_preprocess_one(physionet_training_a: Path | None) -> None:
    if physionet_training_a is None:
        pytest.skip("Download sample first: python scripts/download_physionet_sample.py")

    wavs = sorted(physionet_training_a.glob("a*.wav"))
    wav = wavs[0]
    labels = dl.load_label_lookup(physionet_training_a / "REFERENCE.csv")
    out = dl.load_and_preprocess(wav, labels)
    assert out is not None
    sig, sr, meta = out
    assert sr > 0
    assert meta["recording_id"] == wav.stem
    assert meta["label"] in {"normal", "abnormal", "unsure"}
    assert len(sig) > 0
    assert np.all(np.isfinite(sig))


@pytest.mark.integration
def test_physionet_sample_manifest_subset(
    monkeypatch: pytest.MonkeyPatch, physionet_training_a: Path | None, tmp_path: Path
) -> None:
    if physionet_training_a is None:
        pytest.skip("Download sample first: python scripts/download_physionet_sample.py")

    # Copy only first 5 recordings into an isolated tree for fast deterministic run
    subset_root = tmp_path / "data_subset"
    split = subset_root / "training-a"
    split.mkdir(parents=True)
    wavs = sorted(physionet_training_a.glob("a*.wav"))[:5]
    assert len(wavs) == 5
    lines = []
    for w in wavs:
        shutil_dest = split / w.name
        shutil_dest.write_bytes(w.read_bytes())
        row = next(
            ln
            for ln in (physionet_training_a / "REFERENCE.csv").read_text(encoding="utf-8").splitlines()
            if ln.startswith(w.stem + ",")
        )
        lines.append(row)
    (split / "REFERENCE.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    processed = tmp_path / "processed"
    manifest = tmp_path / "manifest.csv"
    monkeypatch.setattr(dl, "DATASET_ROOT", subset_root)
    monkeypatch.setattr(dl, "PROCESSED_DIR", processed)
    monkeypatch.setattr(dl, "MANIFEST_CSV", manifest)

    dl.run_preprocessing()
    df = pd.read_csv(manifest)
    assert len(df) == 5
