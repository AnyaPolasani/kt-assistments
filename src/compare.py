"""Paired comparison of models on one split: AUC difference vs a reference model, overall and by
history length, with 95% student-bootstrap intervals.
    python -m src.compare --split val --ref logistic_regression --models dkt_default"""
import argparse

import numpy as np
import pandas as pd

from src.evaluate import BUCKETS, auc_diff_ci, bucket_label, bucket_report

KEY = 100_000


def load_aligned(split, models):
    """Align every model's predictions on (student, prior-answer count)."""
    base = np.load(f"data/processed/preds/{split}_baselines.npz")
    keep = base["mask"]
    key = base["user"][keep].astype(np.int64) * KEY + base["pos"][keep]
    out = {"y": base["y"][keep], "pos": base["pos"][keep], "user": base["user"][keep]}
    for name in ("majority", "skill_average", "logistic_regression", "bkt"):
        if name in base.files:
            out[name] = base[name][keep]
    for m in models:
        z = np.load(f"data/processed/preds/{split}_{m}.npz")
        k = z["user"].astype(np.int64) * KEY + z["pos"]
        order = pd.Series(np.arange(len(k)), index=k).reindex(key).to_numpy()
        assert not np.isnan(order).any() and len(k) == len(key), "prediction sets differ"
        order = order.astype(int)
        assert (z["y"][order] == out["y"]).all(), "labels do not line up"
        out[m] = z["p"][order]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--ref", default="logistic_regression")
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    d = load_aligned(a.split, a.models)
    for m in a.models:
        print(f"\n{m} minus {a.ref} ({a.split}); paired student-bootstrap 95% intervals")
        r = auc_diff_ci(d["y"], d[m], d[a.ref], d["pos"], d["user"])
        print(f"  overall: {r['diff']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  n={r['n_pred']}")
        for lo, hi in BUCKETS:
            r = auc_diff_ci(d["y"], d[m], d[a.ref], d["pos"], d["user"], lo=lo, hi=hi)
            print(f"  {bucket_label(lo, hi):>7}: {r['diff']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  n={r['n_pred']}")
        rows = bucket_report(d["y"], d[m], d["pos"], d["user"])
        print("  " + m + " AUC by history: " + ", ".join(f"{x['bucket']}: {x['auc']:.3f}" for x in rows))
