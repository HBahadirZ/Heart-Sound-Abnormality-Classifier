#!/usr/bin/env python3
"""
Run stratified k-fold CV for RF and SVM on log-mel and MFCC (full extracted set),
write stable outputs under outputs/eval/, and emit Overleaf-ready table + paragraph
plus a short failure-case note for the report.

Usage (from repository root):

    python scripts/run_final_kfold_writeup.py
    python scripts/run_final_kfold_writeup.py --k 5 --failure-top-k 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import evaluate_kfold  # noqa: E402
from src.loader import load_features  # noqa: E402


def _fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    return f"{x:.{nd}f}"


def build_latex_table(rows: list[dict], n_samples: int, k: int) -> str:
    """Pooled OOF metrics; sensitivity column = recall on abnormal."""
    caption = (
        rf"\caption{{Stratified ${k}$-fold cross-validation on \textbf{{{n_samples}}} recordings "
        rf"(PhysioNet 2016). Metrics use pooled out-of-fold predictions; abnormal ($-1$) is the "
        rf"positive class, so \emph{{sensitivity}} is recall on abnormal.}}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        caption,
        r"\label{tab:cv-baselines-sklearn}",
        r"\begin{tabular}{llcccccc}",
        r"\hline",
        r"Model & Features & Acc. & Prec. & Sens. & Spec. & F$_1$ & AUC \\",
        r"\hline",
    ]
    for r in rows:
        auc = r.get("auc")
        lines.append(
            f"{r['model_tex']} & {r['feature_tex']} & "
            f"{_fmt(r['accuracy'])} & {_fmt(r['precision'])} & {_fmt(r['recall'])} & "
            f"{_fmt(r['specificity'])} & {_fmt(r['f1'])} & {_fmt(auc)} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def build_latex_paragraph(rows: list[dict], n_samples: int, k: int) -> str:
    def _score(r: dict) -> tuple[float, float]:
        auc = r.get("auc")
        return (float(auc) if auc is not None else -1.0, float(r["f1"]))

    best = max(rows, key=_score)
    auc_tex = _fmt(best["auc"]) if best.get("auc") is not None else "---"
    has_cnn = any(r.get("model") == "cnn" for r in rows)

    if has_cnn:
        title = r"\paragraph{Classical and CNN baselines.}"
        methods = (
            rf"We evaluated \textbf{{stratified ${k}$-fold}} cross-validation on the full extracted "
            rf"dataset ($N={n_samples}$). Random Forest and RBF-SVM (class-weighted, Platt "
            r"probabilities for AUC) used flattened log-mel tensors and MFCCs; a compact 2D CNN "
            r"was trained on log-mel maps ($1\times128\times313$). "
            r"Table~\ref{tab:cv-baselines-sklearn} reports pooled out-of-fold accuracy, precision, "
            r"sensitivity (abnormal recall), specificity, F$_1$, and ROC-AUC. "
        )
    else:
        title = r"\paragraph{Traditional baselines.}"
        methods = (
            rf"We evaluated sklearn baselines on the full extracted dataset ($N={n_samples}$) using "
            rf"\textbf{{stratified ${k}$-fold}} cross-validation. Random Forest and RBF-SVM "
            r"(class-weighted, probability for AUC) were trained on flattened log-mel tensors and "
            r"MFCC tensors. Table~\ref{tab:cv-baselines-sklearn} summarises pooled out-of-fold "
            r"accuracy, precision, sensitivity (abnormal recall), specificity, F$_1$, and ROC-AUC. "
        )

    lines = [
        title,
        methods,
        rf"The strongest configuration in this sweep was \textbf{{{best['model_tex']}}} on "
        rf"\textbf{{{best['feature_tex']}}} (AUC $=${auc_tex}; "
        rf"F$_1$ $=${_fmt(best['f1'])}). ",
        r"Failure modes are catalogued under \texttt{outputs/eval/writeup/} and per-run "
        r"\texttt{failure\_cases.csv} files (high-confidence false positives and false negatives).",
        "",
    ]
    return "\n".join(lines)


def build_failure_discussion_md(writeup_dir: Path, configs: list[tuple[str, str]]) -> None:
    """Short markdown listing top mistakes for a few configs (copy-paste into report)."""
    parts = [
        "# Failure cases (high-confidence mistakes)\n",
        "False positives (FP): true normal, predicted abnormal. "
        "False negatives (FN): true abnormal, predicted normal. "
        "Rows are ranked by predicted P(abnormal): FP by highest first, FN by lowest first.\n",
    ]
    for model, feat in configs:
        sub = writeup_dir.parent / f"kfold5_{model}_{feat}"
        csv_path = sub / "failure_cases.csv"
        if not csv_path.exists():
            parts.append(f"\n## {model} / {feat}\n*(run missing: {csv_path})*\n")
            continue
        parts.append(f"\n## {model.upper()} — {feat}\n")
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                parts.append(
                    f"- **{row['error_type']}** `record_id={row['record_id']}` "
                    f"fold {row['fold']}, P(abn)={row['prob_abnormal']}\n"
                )
    out = writeup_dir / "failure_cases_discussion.md"
    out.write_text("".join(parts), encoding="utf-8")
    print(f"[saved] {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Final k-fold CV + Overleaf snippets")
    ap.add_argument("--k", type=int, default=5, help="Number of CV folds")
    ap.add_argument("--failure-top-k", type=int, default=5, dest="failure_top_k")
    args = ap.parse_args()

    _, _, labels = load_features()
    n_samples = len(labels)

    writeup_dir = ROOT / "outputs" / "eval" / "writeup"
    writeup_dir.mkdir(parents=True, exist_ok=True)

    combos = [("rf", "mel"), ("rf", "mfcc"), ("svm", "mel"), ("svm", "mfcc")]
    summary_rows: list[dict] = []

    for model, feat in combos:
        out_dir = ROOT / "outputs" / "eval" / f"kfold{args.k}_{model}_{feat}"
        print(f"\n>>> {model} + {feat} -> {out_dir}")
        m_agg, _ = evaluate_kfold(
            model, feat, args.k, str(out_dir), failure_top_k=args.failure_top_k
        )
        model_tex = "Random Forest" if model == "rf" else "SVM (RBF)"
        feature_tex = "Log-mel" if feat == "mel" else "MFCC"
        summary_rows.append({
            "model": model,
            "feature": feat,
            "model_tex": model_tex,
            "feature_tex": feature_tex,
            "accuracy": m_agg["accuracy"],
            "precision": m_agg["precision"],
            "recall": m_agg["recall"],
            "specificity": m_agg["specificity"],
            "f1": m_agg["f1"],
            "auc": m_agg.get("auc"),
        })

    table_path = writeup_dir / "cv_baselines_table.tex"
    table_path.write_text(
        build_latex_table(summary_rows, n_samples, args.k), encoding="utf-8"
    )
    print(f"\n[saved] {table_path}")

    para_path = writeup_dir / "cv_baselines_paragraph.tex"
    para_path.write_text(build_latex_paragraph(summary_rows, n_samples, args.k), encoding="utf-8")
    print(f"[saved] {para_path}")

    json_path = writeup_dir / "cv_baselines_summary.json"
    json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"[saved] {json_path}")

    build_failure_discussion_md(writeup_dir, [("rf", "mel"), ("svm", "mel")])


if __name__ == "__main__":
    main()
