#!/usr/bin/env python3
"""
Stratified k-fold CNN on log-mel spectrograms (proposal §5).
Writes the same artifact layout as sklearn baselines: predictions.npz, plots,
aggregate_metrics.json, failure_cases.csv, and one checkpoint per fold.

Usage (from repository root, after `python src/run.py`):

    python scripts/train_cnn_kfold.py
    python scripts/train_cnn_kfold.py --k 5 --epochs 30 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import _write_failure_cases_csv  # noqa: E402
from src.loader import load_features, stratified_kfold  # noqa: E402
from src.metrics import compute_metrics, generate_full_report  # noqa: E402
from src.models.cnn.heart_cnn import HeartSoundCNN  # noqa: E402


def _class_weights(y: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Balanced weights for CrossEntropy; y in {0,1} with 1 = abnormal."""
    n = len(y)
    n0 = max((y == 0).sum().item(), 1)
    n1 = max((y == 1).sum().item(), 1)
    w0 = n / (2.0 * n0)
    w1 = n / (2.0 * n1)
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


def _labels_to_torch(labels: np.ndarray) -> np.ndarray:
    """Map PhysioNet {-1,1} -> {1,0} where torch 1 = abnormal."""
    return (labels == -1).astype(np.int64)


def _preds_to_physio(y_cls: np.ndarray) -> np.ndarray:
    """Map argmax class 0=normal (+1), 1=abnormal (-1)."""
    out = np.empty_like(y_cls, dtype=np.int8)
    out[y_cls == 0] = 1
    out[y_cls == 1] = -1
    return out


def train_one_fold(
    model: torch.nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
) -> tuple[torch.nn.Module, float]:
    w = _class_weights(y_tr, device)
    crit = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=3
    )

    ds = TensorDataset(X_tr, y_tr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    best_auc = -1.0
    best_state: dict | None = None

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_va.to(device))
            prob = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        y_va_np = y_va.numpy()
        try:
            auc = roc_auc_score(y_va_np, prob)
        except ValueError:
            auc = 0.5
        sched.step(auc)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_auc = max(best_auc, 0.0)
    model.load_state_dict(best_state)
    return model, float(best_auc)


def main() -> None:
    ap = argparse.ArgumentParser(description="K-fold CNN on log-mel features")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--failure-top-k", type=int, default=5, dest="failure_top_k")
    ap.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Default: outputs/eval/kfold{K}_cnn_mel",
    )
    args = ap.parse_args()

    outdir = Path(args.outdir or f"outputs/eval/kfold{args.k}_cnn_mel")
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[cnn] device={device}")

    log_mels, _, labels, record_ids = load_features(return_record_ids=True)
    X = torch.from_numpy(np.ascontiguousarray(log_mels, dtype=np.float32))
    y = torch.from_numpy(_labels_to_torch(labels))

    fold_metrics: list[dict] = []
    all_y_true: list[int] = []
    all_y_pred: list[int] = []
    all_y_prob: list[float] = []
    all_fold_idx: list[int] = []
    all_record_ids: list[str] = []

    for fold, (tr_idx, va_idx) in enumerate(stratified_kfold(labels, k=args.k)):
        print(f"\n{'='*40}  CNN Fold {fold + 1}/{args.k}  {'='*40}")
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        torch.manual_seed(42 + fold)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42 + fold)

        model = HeartSoundCNN().to(device)
        model, best_auc = train_one_fold(
            model,
            X_tr,
            y_tr,
            X_va,
            y_va,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        print(f"  Fold {fold + 1}: best val AUC (abnormal) ~ {best_auc:.4f}")

        ckpt_path = outdir / f"cnn_fold{fold + 1}_best.pt"
        torch.save(
            {"model_state": model.state_dict(), "fold": fold + 1, "val_auc": best_auc},
            ckpt_path,
        )
        print(f"  [saved] {ckpt_path}")

        model.eval()
        with torch.no_grad():
            logits_va = model(X_va.to(device))
            prob = F.softmax(logits_va, dim=1)[:, 1].cpu().numpy()
            pred_cls = logits_va.argmax(dim=1).cpu().numpy()
        y_pred_phys = _preds_to_physio(pred_cls)
        y_va_phys = np.where(y_va.numpy() == 1, -1, 1).astype(np.int8)

        m = compute_metrics(y_va_phys, y_pred_phys, prob)
        m["fold"] = fold + 1
        fold_metrics.append(m)
        print(
            f"  Fold {fold + 1}:  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  "
            f"auc={m.get('auc', float('nan')):.4f}"
        )

        all_y_true.extend(y_va_phys.tolist())
        all_y_pred.extend(y_pred_phys.tolist())
        all_y_prob.extend(prob.ravel().tolist())
        all_fold_idx.extend([fold + 1] * len(va_idx))
        all_record_ids.extend(record_ids[va_idx].tolist())

    all_y_true_a = np.array(all_y_true)
    all_y_pred_a = np.array(all_y_pred)
    all_y_prob_a = np.array(all_y_prob)

    print(f"\n{'='*40}  CNN Aggregated ({args.k}-Fold OOF)  {'='*40}")
    m_agg = generate_full_report(
        all_y_true_a, all_y_pred_a, all_y_prob_a, output_dir=str(outdir)
    )

    with open(outdir / "fold_metrics.json", "w") as f:
        json.dump(fold_metrics, f, indent=2)
    with open(outdir / "aggregate_metrics.json", "w") as f:
        json.dump(m_agg, f, indent=2)
    np.savez(
        outdir / "predictions.npz",
        y_true=all_y_true_a,
        y_pred=all_y_pred_a,
        y_prob=all_y_prob_a,
    )
    _write_failure_cases_csv(
        str(outdir / "failure_cases.csv"),
        all_y_true_a,
        all_y_pred_a,
        all_y_prob_a,
        all_fold_idx,
        all_record_ids,
        top_k=args.failure_top_k,
    )
    print(f"\n[cnn] Done. Artifacts under {outdir.resolve()}")


if __name__ == "__main__":
    main()
