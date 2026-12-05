"""Tuning plots: validation AUC and accuracy as ONE hyperparameter changes (others at default).
Also writes the same numbers as a table (results/sweeps.csv).   python -m src.sweep_plots"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PARAMS = {"dkt": ["hidden", "dropout", "lr"], "sakt": ["dim", "heads", "dropout", "lr"]}
NAMES = {"dkt": "DKT (LSTM)", "sakt": "SAKT (attention)"}
COLOR = {"dkt": "#257de0", "sakt": "#f47230"}            # one fixed color per model
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
YLIM = {"auc": (0.715, 0.760), "accuracy": (0.705, 0.735)}   # same limits for both models


def load():
    r = pd.read_csv("results/results.csv")
    r = r[r.model.isin(PARAMS) & (r.split == "val")].copy()
    hp = r.hyperparams.apply(json.loads)
    r["tag"] = hp.apply(lambda d: d.get("tag", ""))
    for k in ("hidden", "dim", "heads", "dropout", "lr"):
        r[k] = hp.apply(lambda d, k=k: d.get(k))
    return r.drop_duplicates(["model", "tag"], keep="last"), pd.read_csv("results/results.csv")


def fmt(v):
    return f"{v:g}"


def main():
    runs, allr = load()
    lr_row = allr[(allr.model == "logistic_regression") & (allr.split == "val")].iloc[-1]
    ref = {"auc": float(lr_row.auc), "accuracy": float(lr_row.accuracy)}
    tidy = []
    for model, params in PARAMS.items():
        m = runs[runs.model == model]
        fig, axes = plt.subplots(2, len(params), figsize=(3.4 * len(params), 6.0), sharey="row")
        for j, p in enumerate(params):
            pts = m[(m.tag == "default") | m.tag.str.startswith(p + "_")].sort_values(p)
            default_val = m[m.tag == "default"].iloc[0][p]
            xs = list(range(len(pts)))
            labels = [fmt(v) + ("\n(default)" if v == default_val else "") for v in pts[p]]
            for i, (metric, ylab) in enumerate((("auc", "Validation AUC"), ("accuracy", "Validation accuracy"))):
                ax = axes[i][j]
                ax.axhline(ref[metric], color=MUTED, lw=1.2, ls="--", zorder=1)
                ax.plot(xs, pts[metric], color=COLOR[model], lw=2, marker="o", ms=8,
                        mec="white", mew=2, zorder=3)
                best = pts[metric].values.argmax()
                below = ref[metric] > pts[metric].values[best]      # keep the label off the reference line
                ax.annotate(f"best {pts[metric].values[best]:.3f}", (xs[best], pts[metric].values[best]),
                            textcoords="offset points", xytext=(0, -20 if below else 12), ha="center",
                            fontsize=9, color=INK)
                ax.set_ylim(*YLIM[metric]); ax.set_xlim(-0.4, len(xs) - 0.6)
                ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9, color=INK)
                ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
                for s in ("top", "right"): ax.spines[s].set_visible(False)
                for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
                ax.tick_params(colors=MUTED, labelsize=9)
                if j == 0:
                    ax.set_ylabel(ylab, color=INK, fontsize=10)
                    ax.text(0.02, ref[metric], f" logistic regression {ref[metric]:.3f}", color=MUTED, fontsize=8.5,
                            transform=ax.get_yaxis_transform(), va="bottom")
                if i == 1:
                    ax.set_xlabel(p, color=INK, fontsize=10)
            for _, row in pts.iterrows():
                tidy.append({"model": model, "param": p, "value": row[p], "val_auc": row.auc,
                             "val_accuracy": row.accuracy, "val_f1": row.f1, "val_rmse": row.rmse,
                             "is_default": row[p] == default_val})
        fig.suptitle(f"{NAMES[model]}: validation performance as one hyperparameter changes (others at default)",
                     fontsize=11, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        Path("results/figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(f"results/figures/sweep_{model}.png", dpi=160, facecolor="white")
        plt.close(fig)
    t = pd.DataFrame(tidy).round(4)
    t.to_csv("results/sweeps.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
