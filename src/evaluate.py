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
