"""Baselines: majority class, per-skill average, logistic regression, BKT (pyBKT).

Fits on TRAIN and scores on VALIDATION only. This file never opens the test split.
Every model is scored on the same predictions the deep models will make: every answer
except each student's first (overlapping windows give the deep models context). Baselines may
use the student's full earlier history.

Run:  python -m src.baselines
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from src.data import MAX_LEN
from src.evaluate import auc_diff_ci, bucket_report, evaluate, log_result

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
RECENT = 5


def load(split, root="data/processed"):
    df = pd.read_parquet(Path(root) / f"{split}.parquet")
    df = df.sort_values(["user_id", "order_id"], kind="mergesort").reset_index(drop=True)
    df["pos"] = df.groupby("user_id").cumcount()
    return df


def scored_mask(df):
    """Every answer except a student's first is scored."""
    return df["pos"].to_numpy() >= 1


def majority(train, val):
    return np.full(len(val), train["correct"].mean())


def skill_average(train, val):
    rate = train.groupby("skill")["correct"].mean()
    return val["skill"].map(rate).fillna(train["correct"].mean()).to_numpy()


def history_features(df):
    """Numeric features built ONLY from answers before the current one."""
    c = df["correct"]
    by_user = df.groupby("user_id")["correct"]
    by_skill = df.groupby(["user_id", "skill"])["correct"]
    n = df.groupby("user_id").cumcount()
    right = by_user.cumsum() - c
    sn = df.groupby(["user_id", "skill"]).cumcount()
    sright = by_skill.cumsum() - c
    prev = by_user.shift(1)
    recent = (prev.groupby(df["user_id"]).rolling(RECENT, min_periods=1).mean()
              .reset_index(level=0, drop=True).sort_index())
    sprev = by_skill.shift(1)
    return np.column_stack([
        np.log1p(sright), np.log1p(sn - sright), (sright + 1) / (sn + 2),
        (sn == 0).astype(float),
        np.log1p(n), (right + 1) / (n + 2),
        recent.fillna(0.5), prev.fillna(0.5), sprev.fillna(0.5),
    ]).astype(float)


def design(df, n_skills, mean, std):
    num = (history_features(df) - mean) / std
    onehot = sparse.csr_matrix((np.ones(len(df)), (np.arange(len(df)), df["skill"])),
                               shape=(len(df), n_skills))
    return sparse.hstack([onehot, sparse.csr_matrix(num)]).tocsr()


def logistic(train, val, n_skills, C):
    f = history_features(train)
    mean, std = f.mean(0), f.std(0) + 1e-9
    model = LogisticRegression(C=C, max_iter=3000)
    model.fit(design(train, n_skills, mean, std), train["correct"])
    return model.predict_proba(design(val, n_skills, mean, std))[:, 1]


def bkt_forward(df, params, fallback):
    """One-step-ahead BKT predictions: P(correct) is computed BEFORE seeing the answer."""
    out = np.full(len(df), fallback, dtype=float)
    skill, y = df["skill"].to_numpy(), df["correct"].to_numpy()
    for (_, k), idx in df.groupby(["user_id", "skill"], sort=False).indices.items():
        if k not in params:
            continue
        L, T, G, S, F = params[k]
        for i in idx:
            p = L * (1 - S) + (1 - L) * G
            out[i] = p
            # Guard against degenerate fitted parameters (p exactly 0 or 1). Then the numerator is
            # also 0, so the posterior is 0 and clipping the denominator changes nothing otherwise.
            pc = min(max(p, 1e-9), 1 - 1e-9)
            post = min(max(L * (1 - S) / pc if y[i] else L * S / (1 - pc), 0.0), 1.0)
            L = post * (1 - F) + (1 - post) * T
    return out


def fit_bkt(train, seed=42, num_fits=5):
    from pyBKT.models import Model
    data = pd.DataFrame({"order_id": train["order_id"], "user_id": train["user_id"],
                         "skill_name": train["skill"].map(lambda s: f"s{s:03d}"),
                         "correct": train["correct"]})
    model = Model(seed=seed, num_fits=num_fits)
    model.fit(data=data)
    p = model.params()["value"]
    params = {}
    for name in data["skill_name"].unique():
        get = lambda key: float(p.loc[(name, key)].iloc[0])
        params[int(name[1:])] = (get("prior"), get("learns"), get("guesses"),
                                 get("slips"), get("forgets"))
    return model, params


def main():
    train, val = load("train"), load("val")
    n_skills = json.loads(Path("data/processed/meta.json").read_text())["cleaning"]["n_skills"]
    mask = scored_mask(val)
    seq = np.load("data/processed/val_win.npz")
    assert mask.sum() == int((seq["length"] - seq["score_from"]).sum()), "scored set differs from deep-model windows"
    y = val["correct"].to_numpy()
    preds, hp = {}, {}

    preds["majority"], hp["majority"] = majority(train, val), {}
    preds["skill_average"], hp["skill_average"] = skill_average(train, val), {}

    sweep = []
    for C in C_GRID:
        p = logistic(train, val, n_skills, C)
        m = evaluate(y[mask], p[mask])
        sweep.append({"C": C, "auc": m["auc"], "rmse": m["rmse"]})
        print("LR", sweep[-1], flush=True)
    best = max(sweep, key=lambda r: r["auc"])["C"]
    preds["logistic_regression"] = logistic(train, val, n_skills, best)
    hp["logistic_regression"] = {"C": best, "recent_window": RECENT}
    pd.DataFrame(sweep).to_csv("results/lr_c_sweep.csv", index=False)

    bkt_file = Path("results/bkt_params.json")
    if bkt_file.exists() and "--refit-bkt" not in sys.argv:
        params = {int(k): tuple(v) for k, v in json.loads(bkt_file.read_text()).items()}
        print("BKT: reusing fitted parameters from results/bkt_params.json (--refit-bkt to refit)")
    else:
        model, params = fit_bkt(train)
    preds["bkt"] = bkt_forward(val, params, train["correct"].mean())
    hp["bkt"] = {"num_fits": 5, "forgets": False, "seed": 42}
    degenerate = sum(1 for v in params.values() if v[2] > 0.5 or v[3] > 0.5)
    print(f"BKT skills fitted: {len(params)}, with guess or slip > 0.5: {degenerate}")
    unseen = (~val["skill"].isin(list(params))).to_numpy()
    print("scored val rows on skills unseen in train:", int((unseen & mask).sum()))

    for name, p in preds.items():
        m = evaluate(y[mask], p[mask])
        log_result(name, "val", m, hp[name])
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})

    Path("data/processed/preds").mkdir(exist_ok=True)
    np.savez_compressed("data/processed/preds/val_baselines.npz", mask=mask, y=y,
                        pos=val["pos"], user=val["user_id"], **preds)
    (Path("results") / "bkt_params.json").write_text(json.dumps(params))

    rows = []
    for name in ("skill_average", "logistic_regression", "bkt"):
        for r in bucket_report(y[mask], preds[name][mask], val["pos"][mask], val["user_id"][mask]):
            rows.append({"model": name, **r})
    pd.DataFrame(rows).to_csv("results/val_history_buckets.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("LR - BKT AUC:", auc_diff_ci(y[mask], preds["logistic_regression"][mask], preds["bkt"][mask],
                                       val["pos"][mask], val["user_id"][mask]))
    print("scored:", int(mask.sum()), "of which pos>=200:", int((val["pos"][mask] >= MAX_LEN).sum()))


if __name__ == "__main__":
    main()
