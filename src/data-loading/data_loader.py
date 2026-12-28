import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from constants import (  # type: ignore[import]
    DATASET_ROOT,
    FILTER_ORDER,
    HIGHCUT_HZ,
    LABEL_MAP,
    LOWCUT_HZ,
    MANIFEST_CSV,
    PROCESSED_DIR,
    REFERENCE_FILENAME,
    SPLITS,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
PROCESSED_DIR = Path(PROCESSED_DIR)


def load_label_lookup(reference_csv: Path) -> dict[str, str]:
    """Read one REFERENCE.csv and return {recording_id: label_string}."""
    df = pd.read_csv(reference_csv, header=None, names=["recording_id", "label_num"])
    return {
        str(row["recording_id"]).strip(): LABEL_MAP.get(int(row["label_num"]), "unsure")
        for _, row in df.iterrows()
    }

def load_all_labels() -> dict[str, str]:
    """Merge REFERENCE.csv from every split into one {recording_id: label} dict."""
    all_labels: dict[str, str] = {}
    for split in SPLITS:
        ref_path = DATASET_ROOT / split / REFERENCE_FILENAME
        if not ref_path.exists():
            log.warning("Missing REFERENCE.csv: %s", ref_path)
            continue
        all_labels.update(load_label_lookup(ref_path))
    return all_labels

def discover_wav_files(root: Path = DATASET_ROOT) -> list[Path]:
    """Return a sorted list of the .wav files in the training splits under root.

    PhysioNet's data/validation folder is skipped on purpose: it is a copy of
    training recordings, so including it puts duplicates in different folds.
    """
    return sorted(wav for split in SPLITS for wav in (root / split).rglob("*.wav"))

def load_audio(wav_path: Path) -> tuple[np.ndarray, int] | None:
    """Load a WAV file as a mono float32 array. Returns None on failure."""
    try:
        signal, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    except Exception as exc:
        log.warning("Could not read %s: %s", wav_path.name, exc)
        return None

    if signal.ndim == 2:
        signal = signal.mean(axis=1)

    signal = np.where(np.isfinite(signal), signal, 0.0).astype(np.float32)
    return signal, sr

def preprocess_signal(signal: np.ndarray, sr: int) -> np.ndarray:
    """Remove DC offset, apply band-pass filter (25–400 Hz), and normalise amplitude."""
    # DC offset removal
    signal = (signal - signal.mean()).astype(np.float32)

    # Butterworth band-pass filter
    nyq  = sr / 2.0
    low  = max(LOWCUT_HZ  / nyq, 1e-4)
    high = min(HIGHCUT_HZ / nyq, 0.9999)
    b, a = butter(FILTER_ORDER, [low, high], btype="band")
    signal = filtfilt(b, a, signal).astype(np.float32)

    # Peak normalisation
    peak = np.max(np.abs(signal))
    if peak >= 1e-8:
        signal = (signal / peak).astype(np.float32)

    return signal

def load_and_preprocess(
    wav_path: Path,
    label_lookup: dict[str, str] | None = None,
) -> tuple[np.ndarray, int, dict] | None:
    """Load and preprocess one recording. Returns (signal, sr, metadata) or None."""
    result = load_audio(wav_path)
    if result is None:
        return None

    signal, sr = result
    processed  = preprocess_signal(signal, sr)
    duration   = len(signal) / sr

    label_lookup = label_lookup or {}
    label        = label_lookup.get(wav_path.stem, "unknown")

    meta = {
        "recording_id": wav_path.stem,
        "label":        label,
        "duration_sec": round(float(duration), 4),
    }

    return processed, sr, meta

def run_preprocessing():
    """Preprocess all WAVs, cache as .npy, and write data/manifest.csv."""
    label_lookup = load_all_labels()
    wavs = discover_wav_files(DATASET_ROOT)

    if not wavs:
        log.error("No .wav files found under %s", DATASET_ROOT)
        return

    log.info("Found %d recording(s). Starting preprocessing ...", len(wavs))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], 0

    for i, wav_path in enumerate(wavs, start=1):
        if i % 200 == 0 or i == len(wavs):
            log.info("  (%d / %d) ...", i, len(wavs))

        result = load_and_preprocess(wav_path, label_lookup)
        if result is None:
            log.warning("  Skipped (unreadable): %s", wav_path.name)
            skipped += 1
            continue

        processed, sr, meta = result

        npy_path = PROCESSED_DIR / f"{wav_path.stem}.npy"
        np.save(npy_path, processed)

        rows.append(meta)

    if not rows:
        log.error("No recordings were processed successfully.")
        return

    df = pd.DataFrame(rows).sort_values("recording_id").reset_index(drop=True)
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_CSV, index=False)
    log.info("Manifest saved: %s  (%d rows, %d skipped)", MANIFEST_CSV, len(df), skipped)
