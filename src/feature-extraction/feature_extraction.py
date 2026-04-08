import os
import sys
from pathlib import Path
import numpy as np
import librosa
import data_loader as dl  # type: ignore[import]
from constants import N_MFCC, HOP_LENGTH, OUTPUT_DIR, MAX_FRAMES, N_MELS, LABEL_INT  # type: ignore[import]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data-loading"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

def fix_length(arr):
    """Pad or truncate axis-1 to MAX_FRAMES so every sample has the same shape."""
    if arr.shape[1] >= MAX_FRAMES:
        return arr[:, :MAX_FRAMES]
    return np.pad(arr, ((0, 0), (0, MAX_FRAMES - arr.shape[1])))

def extract_features():
    """
    Outputs (saved to outputs/features/):
      mfccs.npy         – (N, 40, 313)    float32  for SVM / Random Forest
      spectrograms.npy  – (N, 1, 128, 313) float32  for CNN / sklearn (log-mel)
      labels.npy        – (N,)            int8     1 = Normal, -1 = Abnormal, 0 = Unsure
      record_ids.npy    – (N,)            str      recording stem (same row order)
    """
    os.makedirs(f"{OUTPUT_DIR}/features", exist_ok=True)

    label_lookup = dl.load_all_labels()
    wav_files    = dl.discover_wav_files(dl.DATASET_ROOT)

    spectrograms, mfccs, labels, record_ids = [], [], [], []

    for wav_path in sorted(wav_files):
        label = label_lookup.get(wav_path.stem)
        if label not in LABEL_INT:   # skip "unknown" (missing from REFERENCE.csv)
            continue

        result = dl.load_and_preprocess(wav_path, label_lookup)
        if result is None:
            continue

        signal, sr, _ = result

        # Log-mel spectrogram → (1, N_MELS, MAX_FRAMES) float32, normalised [0, 1]
        mel     = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        log_mel = fix_length(log_mel)
        log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-8)
        log_mel = log_mel[np.newaxis, :, :]  # add channel dim → (1, 128, 313)

        # MFCCs → (N_MFCC, MAX_FRAMES) float32
        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
        mfcc = fix_length(mfcc)

        spectrograms.append(log_mel)
        mfccs.append(mfcc)
        labels.append(LABEL_INT[label])
        record_ids.append(wav_path.stem)

    np.save(f"{OUTPUT_DIR}/features/spectrograms.npy", np.array(spectrograms, dtype=np.float32))
    np.save(f"{OUTPUT_DIR}/features/mfccs.npy",        np.array(mfccs,        dtype=np.float32))
    np.save(f"{OUTPUT_DIR}/features/labels.npy",       np.array(labels,       dtype=np.int8))
    np.save(f"{OUTPUT_DIR}/features/record_ids.npy",   np.array(record_ids,   dtype=object))

    print(f"Saved {len(labels)} samples: {labels.count(1)} normal, {labels.count(-1)} abnormal, {labels.count(0)} unsure")

if __name__ == "__main__":
    extract_features()
