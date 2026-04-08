#!/usr/bin/env python3
"""
Proposal §6.1 visualization artifacts:
  - Raw vs band-pass-filtered + normalised waveforms (normal & abnormal examples)
  - Log-mel spectrogram panels for the same recordings

Requires PhysioNet data under data/training-*/ (same layout as README).

Usage (from repository root):

    python scripts/generate_proposal_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/data-loading"))
sys.path.insert(0, str(ROOT / "src/common"))

import data_loader as dl  # noqa: E402
import librosa  # noqa: E402
from constants import HOP_LENGTH, MAX_FRAMES, N_MELS  # noqa: E402


def _fix_length(arr: np.ndarray) -> np.ndarray:
    if arr.shape[1] >= MAX_FRAMES:
        return arr[:, :MAX_FRAMES]
    return np.pad(arr, ((0, 0), (0, MAX_FRAMES - arr.shape[1])))


def _pick_examples():
    label_lookup = dl.load_all_labels()
    normal_path, abnormal_path = None, None
    for wav_path in sorted(dl.discover_wav_files()):
        lab = label_lookup.get(wav_path.stem)
        if lab == "normal" and normal_path is None:
            normal_path = wav_path
        elif lab == "abnormal" and abnormal_path is None:
            abnormal_path = wav_path
        if normal_path and abnormal_path:
            break
    if not normal_path or not abnormal_path:
        raise FileNotFoundError(
            "Could not find one normal and one abnormal .wav under data/. "
            "Download PhysioNet 2016 training splits (see README)."
        )
    return normal_path, abnormal_path


def _plot_raw_vs_filtered(out_path: Path) -> None:
    normal_path, abnormal_path = _pick_examples()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex="col")

    for row, (wav_path, title) in enumerate(
        [(normal_path, "Normal"), (abnormal_path, "Abnormal")]
    ):
        raw_result = dl.load_audio(wav_path)
        if raw_result is None:
            raise RuntimeError(f"Unreadable: {wav_path}")
        raw, sr = raw_result
        filt = dl.preprocess_signal(raw, sr)
        t_raw = np.arange(len(raw)) / sr
        t_f = np.arange(len(filt)) / sr
        max_sec = min(5.0, t_raw[-1])

        axes[row, 0].plot(t_raw, raw, color="C0", lw=0.5)
        axes[row, 0].set_ylabel(f"{title}\namp.")
        axes[row, 0].set_title("Raw (loaded mono)")
        axes[row, 0].set_xlim(0, max_sec)

        axes[row, 1].plot(t_f, filt, color="C1", lw=0.5)
        axes[row, 1].set_title("Filtered 25–400 Hz + peak norm")
        axes[row, 1].set_xlim(0, max_sec)

    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Time (s)")
    fig.suptitle("PCG preprocessing (PhysioNet-style pipeline)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def _log_mel_for_plot(signal: np.ndarray, sr: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = _fix_length(log_mel)
    log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-8)
    return log_mel


def _plot_spectrograms(out_path: Path) -> None:
    normal_path, abnormal_path = _pick_examples()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, wav_path, title in zip(
        axes,
        [normal_path, abnormal_path],
        ["Normal (log-mel)", "Abnormal (log-mel)"],
        strict=True,
    ):
        raw_result = dl.load_audio(wav_path)
        if raw_result is None:
            raise RuntimeError(f"Unreadable: {wav_path}")
        raw, sr = raw_result
        filt = dl.preprocess_signal(raw, sr)
        spec = _log_mel_for_plot(filt, sr)
        im = ax.imshow(spec, aspect="auto", origin="lower", cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("Time frame")
        ax.set_ylabel("Mel bin")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("2D time–frequency inputs used for CNN / baselines", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def main() -> None:
    fig_dir = ROOT / "outputs" / "figures"
    _plot_raw_vs_filtered(fig_dir / "proposal_raw_vs_filtered.png")
    _plot_spectrograms(fig_dir / "proposal_spectrograms.png")


if __name__ == "__main__":
    main()
