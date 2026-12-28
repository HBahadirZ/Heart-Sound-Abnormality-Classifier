"""The PhysioNet label convention (1 = abnormal) must hold from loader to metrics."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data_loader as dl  # noqa: E402
from evaluate import _get_model, _write_failure_cases_csv  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402


def test_known_physionet_record_labels() -> None:
    # PhysioNet publishes a0001 as 1, which means abnormal.
    labels = dl.load_label_lookup(ROOT / "data" / "validation" / "REFERENCE.csv")
    assert labels["a0001"] == "abnormal"


def test_sensitivity_counts_abnormal_cases() -> None:
    y_true = np.array([1, 1, 1, 1, -1, -1])
    y_pred = np.array([1, 1, 1, -1, -1, 1])
    m = compute_metrics(y_true, y_pred, np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.6]))
    assert (m["TP"], m["FN"], m["TN"], m["FP"]) == (3, 1, 1, 1)
    assert m["recall"] == 0.75
    assert m["specificity"] == 0.5
    assert m["auc"] == 0.875


def test_model_probability_is_for_abnormal() -> None:
    X = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
    model = _get_model("lr")
    model.fit(X, np.array([-1, -1, -1, 1, 1, 1]))
    prob = model.predict_proba(np.array([[0.0], [5.0]]))
    assert prob[0] < 0.5 < prob[1]


def test_failure_cases_name_missed_abnormal_as_fn(tmp_path: Path) -> None:
    path = tmp_path / "failures.csv"
    _write_failure_cases_csv(str(path), [1, -1], [-1, 1], [0.1, 0.9], [1, 1], ["missed", "alarm"])
    with open(path, newline="", encoding="utf-8") as f:
        assert {r["record_id"]: r["error_type"] for r in csv.DictReader(f)} == {"missed": "FN", "alarm": "FP"}
