import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

#Config
WAV_DIR    = "data/raw"
LABELS_CSV = "data/REFERENCES.csv"
OUTPUT_DIR = "outputs"
SR         = 2000
LOWCUT     = 25
HIGHCUT    = 400
N_MELS     = 128
N_MFCC     = 40
HOP        = 128
MAX_FRAMES = 313

def bandpass(signal, sr):
    nyq = sr / 2
    b, a = butter(4, [LOWCUT/nyq, HIGHCUT/nyq], btype="band")
    return filtfilt(b, a, signal)

def fix_length(arr):
    if arr.shape[1] >= MAX_FRAMES:
        return arr[:, :MAX_FRAMES]
    return np.pad(arr, ((0, 0), (0, MAX_FRAMES - arr.shape[1])))

os.makedirs(f"{OUTPUT_DIR}/features", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/plots",    exist_ok=True)

# Load labels
df = pd.read_csv(LABELS_CSV, header=None, names=["filename", "label"])
label_map = dict(zip(df["filename"], df["label"]))

log_mels, mfccs, labels, names = [], [], [], []

for fname in sorted(os.listdir(WAV_DIR)):
    if not fname.endswith(".wav"):
        continue

    label_val = label_map.get(fname.replace(".wav", ""), None)
    if label_val not in [1, -1]:
        continue

    signal, sr = librosa.load(f"{WAV_DIR}/{fname}", sr=SR, mono=True)
    signal = bandpass(signal, sr)
    signal = signal / (np.max(np.abs(signal)) + 1e-8)

    mel     = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=N_MELS, hop_length=HOP)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = fix_length(log_mel)
    log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min())
    log_mel = log_mel[np.newaxis, :, :]

    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC, hop_length=HOP)
    mfcc = fix_length(mfcc)

    log_mels.append(log_mel)
    mfccs.append(mfcc)
    labels.append(label_val)
    names.append(fname)

#Saving data
np.save(f"{OUTPUT_DIR}/features/log_mels.npy", np.array(log_mels, dtype=np.float32))
np.save(f"{OUTPUT_DIR}/features/mfccs.npy",    np.array(mfccs,    dtype=np.float32))
np.save(f"{OUTPUT_DIR}/features/labels.npy",   np.array(labels,   dtype=np.int8))

#Plot first 10
maxPlot = 10
for i in range(min(maxPlot, len(names))):
    signal, sr = librosa.load(f"{WAV_DIR}/{names[i]}", sr=SR, mono=True)
    signal = bandpass(signal, sr)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    fig.suptitle(names[i])

    axes[0].plot(signal)
    axes[0].set_title("Waveform")

    librosa.display.specshow(log_mels[i][0], sr=sr, hop_length=HOP, x_axis="time", y_axis="mel", ax=axes[1])
    axes[1].set_title("Log-Mel Spectrogram")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/plots/{names[i].replace('.wav', '')}.png", dpi=150)
    plt.close()
