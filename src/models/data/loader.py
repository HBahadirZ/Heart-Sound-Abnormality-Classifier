'''
The purpose of this loader is to generate random placeholder data that simulates
the output of Mastaan and Garrett's preprocessing pipeline.

Replace random() calls with load() once real features arrive.

Expected data format:
- MFCCs:        (N_samples, 40, 313_time_frames) float32: for SVM / Random Forest
- Spectrograms: (N_samples, 1_channel, 128_mel_frequency, 313_time_frames) float32: for CNN, normalized to [0, 1]
- Labels:       (N_samples,) int8: 0 = Normal, 1 = Abnormal (Unsure excluded)
'''
from numpy import random, float32, int8, load
from sklearn.model_selection import train_test_split

def load_features(mode="mfcc", n_samples=200, random_state=42):
    # Mode: "mfcc" for SVM/RF, "spectrogram" for CNN
    
    random.seed(random_state)

    if mode == "mfcc":
        # Shape: (N, 40, T): 40 coefficients, 313 time frames
        X = random.randn(n_samples, 40, 313).astype(float32)

    elif mode == "spectrogram":
        # Shape: (N, 1, 128, T): single channel, 128 mel bins
        X = random.rand(n_samples, 1, 128, 313).astype(float32)

    # Labels: 0 = Normal, 1 = Abnormal
    y = random.randint(0, 2, size=(n_samples,)).astype(int8)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    return X_train, X_val, y_train, y_val