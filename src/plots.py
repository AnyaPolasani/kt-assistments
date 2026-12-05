"""Validation figures for the baselines.  Run:  python -m src.plots"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})


def lr_sweep():
    d = pd.read_csv("results/lr_c_sweep.csv")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(d.C, d.auc, marker="o", lw=2, color="#2a78d6")
    ax.set(xscale="log", xlabel="C (inverse regularization strength)", ylabel="validation AUC",
           title="Logistic regression: tuning C")
    fig.tight_layout(); fig.savefig("results/figures/lr_c_sweep.png")


def buckets():
    d = pd.read_csv("results/val_history_buckets.csv")
    styles = {"logistic_regression": ("#2a78d6", "o", "Logistic regression"),
              "bkt": ("#1baf7a", "s", "BKT"),
              "skill_average": ("#eda100", "^", "Per-skill average")}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (name, (color, marker, label)) in enumerate(styles.items()):
        g = d[d.model == name]
        x = np.arange(len(g)) + (i - 1) * 0.08
        ax.errorbar(x, g.auc, yerr=[g.auc - g.ci_low, g.ci_high - g.auc], marker=marker,
                    color=color, label=label, lw=2, capsize=3)
    ax.set_xticks(range(len(g)), [f"{b}\n({n} students)" for b, n in zip(g.bucket, g.n_students)])
    ax.set(xlabel="number of earlier answers", ylabel="validation AUC",
           title="Baselines by history length (95% student bootstrap)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/figures/val_history_buckets.png")


if __name__ == "__main__":
    lr_sweep(); buckets()
