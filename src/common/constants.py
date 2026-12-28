from pathlib import Path

# Paths
DATASET_ROOT: Path = Path(__file__).resolve().parents[2] / "data"
MANIFEST_CSV: Path = DATASET_ROOT / "manifest.csv"

# Dataset structure
SPLITS: list[str] = ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]
REFERENCE_FILENAME: str      = "REFERENCE.csv"

# PhysioNet/CinC 2016 convention: 1 = abnormal, -1 = normal
LABEL_MAP= {1: "abnormal", -1: "normal", 0: "unsure"}
LABEL_INT= {"normal": -1, "abnormal": 1, "unsure": 0}

# Preprocessing – Butterworth band-pass filter
LOWCUT_HZ:    float = 25.0
HIGHCUT_HZ:   float = 400.0
FILTER_ORDER: int   = 4

# Feature extraction
N_MFCC:     int = 40
HOP_LENGTH: int = 128

OUTPUT_DIR    = "outputs"
PROCESSED_DIR = "outputs/processed"
MAX_FRAMES = 313
N_MELS     = 128