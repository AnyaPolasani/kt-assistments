"""One shared evaluation + logging function so every model is scored identically."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_squared_error, roc_auc_score)

COLUMNS = ["timestamp", "model", "split", "accuracy", "f1", "auc", "rmse",
           "tn", "fp", "fn", "tp", "n", "hyperparams"]


def evaluate(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)) if both else float("nan"),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_prob))),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "n": int(len(y_true)),
    }


def log_result(model, split, metrics, hyperparams=None, path="results/results.csv"):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "split": split,
           **metrics, "hyperparams": json.dumps(hyperparams or {}, sort_keys=True)}
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


# ---------------------------------------------------------------------------
# History-length analysis with student-level bootstrap confidence intervals.
# Predictions from one student are not independent, so we resample STUDENTS.
# pos = number of prior answers by that student (0 for their first answer).
# ---------------------------------------------------------------------------
BUCKETS = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 10**9)]


def bucket_label(lo, hi):
    return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"


def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _groups(idx, user):
    """Split prediction indices into one array per student."""
    order = np.argsort(user[idx], kind="stable")
    idx = idx[order]
    _, first = np.unique(user[idx], return_index=True)
    return np.split(idx, first[1:])


def _resample(groups, rng):
    pick = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[i] for i in pick])


def bucket_report(y_true, y_prob, pos, user, buckets=BUCKETS, n_boot=200, seed=0):
    """AUC per history-length bucket with a 95% student-bootstrap interval."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos, user = np.asarray(pos), np.asarray(user)
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi in buckets:
        idx = np.where((pos >= lo) & (pos <= hi))[0]
        row = {"bucket": bucket_label(lo, hi), "n_pred": int(len(idx)),
               "n_students": int(len(np.unique(user[idx]))) if len(idx) else 0,
               "auc": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
        if len(idx):
            groups = _groups(idx, user)
            row["auc"] = _auc(y_true[idx], y_prob[idx])
            boots = [_auc(y_true[ii], y_prob[ii])
                     for ii in (_resample(groups, rng) for _ in range(n_boot))]
            if not np.all(np.isnan(boots)):
                row["ci_low"], row["ci_high"] = (float(v) for v in np.nanpercentile(boots, [2.5, 97.5]))
        rows.append(row)
    return rows


def auc_diff_ci(y_true, p_a, p_b, pos, user, lo=0, hi=10**9, n_boot=200, seed=0):
    """AUC(model a) - AUC(model b) on predictions with lo <= pos <= hi, with a paired
    student-bootstrap 95% interval (both models are scored on the same resamples)."""
    y_true = np.asarray(y_true).astype(int)
    p_a, p_b = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    pos, user = np.asarray(pos), np.asarray(user)
    idx = np.where((pos >= lo) & (pos <= hi))[0]
    groups = _groups(idx, user)
    rng = np.random.default_rng(seed)
    point = _auc(y_true[idx], p_a[idx]) - _auc(y_true[idx], p_b[idx])
    diffs = []
    for _ in range(n_boot):
        ii = _resample(groups, rng)
        diffs.append(_auc(y_true[ii], p_a[ii]) - _auc(y_true[ii], p_b[ii]))
    low, high = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci_low": float(low), "ci_high": float(high), "n_pred": int(len(idx))}
