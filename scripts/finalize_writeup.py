#!/usr/bin/env python3
"""
After sklearn writeup + CNN training, merge CNN aggregate metrics into the Overleaf table.

Reads:
  outputs/eval/writeup/cv_baselines_summary.json   (from run_final_kfold_writeup.py)
  outputs/eval/kfold{K}_cnn_mel/aggregate_metrics.json

Writes:
  outputs/eval/writeup/cv_baselines_table_full.tex
  outputs/eval/writeup/cv_baselines_paragraph_full.tex
  outputs/eval/writeup/cv_baselines_summary_full.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_final_kfold_writeup as rfw  # noqa: E402
from src.loader import load_features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument(
        "--cnn-json",
        type=str,
        default=None,
        help="Path to CNN aggregate_metrics.json",
    )
    args = ap.parse_args()

    writeup = ROOT / "outputs" / "eval" / "writeup"
    base_summary = writeup / "cv_baselines_summary.json"
    if not base_summary.is_file():
        raise FileNotFoundError(
            f"Missing {base_summary}. Run scripts/run_final_kfold_writeup.py first."
        )

    rows = json.loads(base_summary.read_text(encoding="utf-8"))
    cnn_rel = args.cnn_json or f"outputs/eval/kfold{args.k}_cnn_mel/aggregate_metrics.json"
    cnn_path = Path(cnn_rel)
    if not cnn_path.is_absolute():
        cnn_path = ROOT / cnn_path
    if not cnn_path.is_file():
        raise FileNotFoundError(
            f"Missing {cnn_path}. Run scripts/train_cnn_kfold.py first "
            f"(or pass --cnn-json)."
        )

    m = json.loads(cnn_path.read_text(encoding="utf-8"))
    rows.append(
        {
            "model": "cnn",
            "feature": "mel",
            "model_tex": "CNN",
            "feature_tex": "Log-mel",
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "specificity": m["specificity"],
            "f1": m["f1"],
            "auc": m.get("auc"),
        }
    )

    _, _, labels = load_features()
    n_samples = len(labels)

    (writeup / "cv_baselines_table_full.tex").write_text(
        rfw.build_latex_table(rows, n_samples, args.k), encoding="utf-8"
    )
    (writeup / "cv_baselines_paragraph_full.tex").write_text(
        rfw.build_latex_paragraph(rows, n_samples, args.k), encoding="utf-8"
    )
    (writeup / "cv_baselines_summary_full.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(f"[saved] {writeup / 'cv_baselines_table_full.tex'}")
    print(f"[saved] {writeup / 'cv_baselines_paragraph_full.tex'}")


if __name__ == "__main__":
    main()
