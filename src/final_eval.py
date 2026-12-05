"""Final scoring of the six SELECTED models on one split, plus analysis tables and figures.

    python -m src.final_eval --split test

The TEST split may be scored only ONCE: this script refuses to run on it if results/results.csv
already holds test rows. Model choices were fixed on validation beforehand:
logistic regression C from validation, BKT parameters fitted on train, DKT default, SAKT combined.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import baselines as B
from src.compare import load_aligned
from src.evaluate import BUCKETS, auc_diff_ci, bucket_label, bucket_report, evaluate, log_result
from src.train import load_split, make_model, predict

DEEP = {"dkt_default": "dkt", "sakt_combined": "sakt"}         # checkpoint tag -> model type
ORDER = ["majority", "skill_average", "bkt", "logistic_regression", "sakt_combined", "dkt_default"]
NAMES = {"majority": "Majority class", "skill_average": "Per-skill average", "bkt": "BKT",
         "logistic_regression": "Logistic regression", "sakt_combined": "SAKT", "dkt_default": "DKT"}
COLOR = {"dkt_default": "#257de0", "sakt_combined": "#f47230", "bkt": "#00b894",
         "logistic_regression": "#666666"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PAIRS = [("dkt_default", "logistic_regression"), ("sakt_combined", "logistic_regression"),
         ("dkt_default", "sakt_combined"), ("logistic_regression", "bkt")]


def make_predictions(split):
    res = pd.read_csv("results/results.csv")
    lr_hp = json.loads(res[(res.model == "logistic_regression") & (res.split == "val")].hyperparams.iloc[-1])
    train, ev = B.load("train"), B.load(split)
    meta = json.loads(Path("data/processed/meta.json").read_text())
    S = meta["cleaning"]["n_skills"]
    params = {int(k): tuple(v) for k, v in json.loads(Path("results/bkt_params.json").read_text()).items()}
    preds = {"majority": B.majority(train, ev), "skill_average": B.skill_average(train, ev),
             "logistic_regression": B.logistic(train, ev, S, lr_hp["C"]),
             "bkt": B.bkt_forward(ev, params, train["correct"].mean())}
    out = Path("data/processed/preds"); out.mkdir(exist_ok=True)
    mask = B.scored_mask(ev)
    np.savez_compressed(out / f"{split}_baselines.npz", mask=mask, y=ev["correct"].to_numpy(),
                        pos=ev["pos"].to_numpy(), user=ev["user_id"].to_numpy(), **preds)
    data = load_split(split)
    hps = {"majority": {}, "skill_average": {}, "bkt": {"forgets": False, "num_fits": 5, "seed": 42},
           "logistic_regression": lr_hp}
    for tag, name in DEEP.items():
        ck = torch.load(f"results/checkpoints/{tag}.pt", weights_only=False)
        model = make_model(name, ck["n_skills"], ck["hp"])
        model.load_state_dict(ck["model"])
        y, p, pos, user = predict(model, data, ck["n_skills"])
        np.savez_compressed(out / f"{split}_{tag}.npz", y=y, p=p, pos=pos, user=user)
        hps[tag] = {**ck["hp"], "tag": tag.split("_", 1)[1]}
    return hps


def confusion_figure(d, keys, path, split):
    fig, axes = plt.subplots(1, len(keys), figsize=(4.3 * len(keys), 4.4))
    for ax, k in zip(np.atleast_1d(axes), keys):
        m = evaluate(d["y"], d[k])
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        pct = cm / cm.sum(1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j] * 100:.0f}% of row", ha="center", va="center",
                        color="white" if pct[i, j] > 0.55 else INK, fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["predicted\nwrong", "predicted\ncorrect"], color=INK)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["actually\nwrong", "actually\ncorrect"], color=INK)
        ax.set_title(f"{NAMES[k]}\naccuracy {m['accuracy']:.3f} · F1 {m['f1']:.3f}", fontsize=10, color=INK)
        for s in ax.spines.values(): s.set_visible(False)
    fig.suptitle(f"Confusion matrices on the {split} set (threshold 0.5; each row sums to 100%)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight"); plt.close(fig)


def history_figure(buckets, path, split):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    labels = [bucket_label(lo, hi) for lo, hi in BUCKETS]
    for off, k in zip((-0.18, -0.06, 0.06, 0.18), ["bkt", "logistic_regression", "sakt_combined", "dkt_default"]):
        rows = buckets[buckets.model == k].set_index("bucket").loc[labels]
        x = np.arange(len(labels)) + off
        ax.errorbar(x, rows.auc, yerr=[rows.auc - rows.ci_low, rows.ci_high - rows.auc], color=COLOR[k],
                    lw=2, marker="o", ms=8, mec="white", mew=1.5, capsize=3, elinewidth=1.2, label=NAMES[k])
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, color=INK)
    ax.set_xlabel("answers the student had already given (history length)", color=INK)
    ax.set_ylabel("AUC (95% student-bootstrap interval)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--no-log", action="store_true", help="do not append to results/results.csv")
    a = ap.parse_args()
    res_path = Path("results/results.csv")
    if a.split == "test" and (a.no_log or (res_path.exists() and (pd.read_csv(res_path).split == "test").any())):
        raise SystemExit("REFUSING: the test set may be scored only once, and it must be logged.")
    out = Path(a.outdir); (out / "figures").mkdir(parents=True, exist_ok=True)
    hps = make_predictions(a.split)
    d = load_aligned(a.split, list(DEEP))
    rows = []
    for k in ORDER:
        m = evaluate(d["y"], d[k])
        rows.append({"model": k, **m})
        if not a.no_log:
            log_result(k.split("_")[0] if k in DEEP else k, a.split, m, hps[k])
    table = pd.DataFrame(rows).round(4)
    table.to_csv(out / f"final_{a.split}_table.csv", index=False)
    print(table[["model", "accuracy", "f1", "auc", "rmse", "n"]].to_string(index=False))
    b = []
    for k in ORDER[1:]:
        for r in bucket_report(d["y"], d[k], d["pos"], d["user"], n_boot=300):
            b.append({"model": k, **r})
    buckets = pd.DataFrame(b)
    buckets.round(4).to_csv(out / f"final_{a.split}_buckets.csv", index=False)
    pr = []
    for x, y in PAIRS:
        r = auc_diff_ci(d["y"], d[x], d[y], d["pos"], d["user"], n_boot=300)
        pr.append({"a": x, "b": y, "bucket": "all", **r})
        for lo, hi in BUCKETS:
            r = auc_diff_ci(d["y"], d[x], d[y], d["pos"], d["user"], lo=lo, hi=hi, n_boot=300)
            pr.append({"a": x, "b": y, "bucket": bucket_label(lo, hi), **r})
    paired = pd.DataFrame(pr)
    paired.round(4).to_csv(out / f"final_{a.split}_paired.csv", index=False)
    print(paired.round(4).to_string(index=False))
    confusion_figure(d, ["majority", "logistic_regression", "dkt_default"], out / "figures" / f"confusion_{a.split}.png", a.split)
    history_figure(buckets, out / "figures" / f"history_{a.split}.png", a.split)
    print("wrote tables and figures to", out)


if __name__ == "__main__":
    main()
