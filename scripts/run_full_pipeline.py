#!/usr/bin/env python3
"""
End-to-end pipeline aligned with the project proposal (README + proposal doc):

  1. Preprocess all WAVs + extract log-mel + MFCC features  (src/run.py)
  2. Sklearn RF/SVM stratified k-fold + Overleaf snippets      (run_final_kfold_writeup.py)
  3. CNN stratified k-fold on log-mel                           (train_cnn_kfold.py)
  4. Merge CNN into master LaTeX table                         (finalize_writeup.py)
  5. Proposal figures (raw vs filtered + spectrograms)          (generate_proposal_figures.py)

Prerequisite: PhysioNet 2016 training data under data/training-a … training-f/

Usage:

    python scripts/run_full_pipeline.py
    python scripts/run_full_pipeline.py --skip-figures
    python scripts/run_full_pipeline.py --cnn-epochs 20
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(r.returncode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="CV folds for sklearn + CNN")
    ap.add_argument("--cnn-epochs", type=int, default=30)
    ap.add_argument("--cnn-batch-size", type=int, default=32)
    ap.add_argument("--failure-top-k", type=int, default=5)
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    py = sys.executable

    run([py, str(ROOT / "src" / "run.py")])

    run(
        [
            py,
            str(ROOT / "scripts" / "run_final_kfold_writeup.py"),
            "--k",
            str(args.k),
            "--failure-top-k",
            str(args.failure_top_k),
        ]
    )

    run(
        [
            py,
            str(ROOT / "scripts" / "train_cnn_kfold.py"),
            "--k",
            str(args.k),
            "--epochs",
            str(args.cnn_epochs),
            "--batch-size",
            str(args.cnn_batch_size),
            "--failure-top-k",
            str(args.failure_top_k),
            "--outdir",
            str(ROOT / "outputs" / "eval" / f"kfold{args.k}_cnn_mel"),
        ]
    )

    run(
        [
            py,
            str(ROOT / "scripts" / "finalize_writeup.py"),
            "--k",
            str(args.k),
        ]
    )

    if not args.skip_figures:
        run([py, str(ROOT / "scripts" / "generate_proposal_figures.py")])

    print(
        "\nPipeline finished. Key outputs:\n"
        f"  - outputs/features/\n"
        f"  - outputs/eval/kfold{args.k}_rf_mel|mfcc|svm_mel|mfcc|cnn_mel/\n"
        f"  - outputs/eval/writeup/cv_baselines_table_full.tex\n"
        f"  - outputs/figures/proposal_*.png\n"
    )


if __name__ == "__main__":
    main()
