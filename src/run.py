import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "data-loading"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "feature-extraction"))

import data_loader as dl  # type: ignore[import]
from feature_extraction import extract_features  # type: ignore[import]

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main():
    log.info("Stage 1 – Preprocessing ...")
    dl.run_preprocessing()

    log.info("Stage 2 – Feature extraction ...")
    extract_features()

    log.info("Done.")


if __name__ == "__main__":
    main()
