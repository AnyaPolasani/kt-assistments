"""Training / evaluation for DKT (and SAKT). Fits on TRAIN, early-stops on VALIDATION AUC and
never opens the test split.

    python -m src.train --model dkt --tag default

A run can be PAUSED by --time-budget (seconds) and resumed by repeating the same command.
Windows are the overlapping 200-answer windows from src.data.build_windows. Training uses every
position >= 1 of every window; evaluation scores only each window's scored positions.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.evaluate import evaluate, log_result
from src.models import DKT, SAKT

DATA, CK, LOGS = Path("data/processed"), Path("results/checkpoints"), Path("results/train_logs")


def load_split(name):
    z = np.load(DATA / f"{name}_win.npz")
    return {k: torch.as_tensor(z[k]) for k in ("q", "r", "length", "user", "start", "score_from")}


def n_skills():
    return json.loads((DATA / "meta.json").read_text())["cleaning"]["n_skills"]


def prepare(q, r, length, S):
    """Shift so that the input at step t holds answers 0..t and the target is answer t+1."""
    T = q.shape[1]
    x = torch.where(q < 0, torch.full_like(q, 2 * S), q + S * r.clamp(min=0))
    j = torch.arange(1, T, device=q.device).unsqueeze(0)        # window index of each target answer
    valid = j < length.unsqueeze(1)
    return x[:, :-1], q[:, 1:].clamp(min=0), r[:, 1:].clamp(min=0).float(), valid, j


def make_model(name, S, hp):
    if name == "dkt":
        return DKT(S, hidden=hp["hidden"], dropout=hp["dropout"], layers=hp["layers"])
    if name == "sakt":
        return SAKT(S, dim=hp["dim"], heads=hp["heads"], dropout=hp["dropout"])
    raise ValueError(name)


def train_epoch(model, data, S, opt, bs, seed):
    model.train()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(data["q"]), generator=g)
    tot, cnt = 0.0, 0
    for i in range(0, len(perm), bs):
        b = perm[i:i + bs]
        L = data["length"][b]
        T = int(L.max())
        inter, nq, y, valid, _ = prepare(data["q"][b][:, :T], data["r"][b][:, :T], L, S)
        loss = F.binary_cross_entropy_with_logits(model(inter, nq)[valid], y[valid])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * int(valid.sum()); cnt += int(valid.sum())
    return tot / cnt


@torch.no_grad()
def predict(model, data, S, bs=256):
    """Probabilities for the SCORED positions: returns y, p, pos (prior answers), user."""
    model.eval()
    ys, ps, pos, users = [], [], [], []
    for i in range(0, len(data["q"]), bs):
        sl = slice(i, i + bs)
        L = data["length"][sl]
        T = int(L.max())
        inter, nq, y, valid, j = prepare(data["q"][sl][:, :T], data["r"][sl][:, :T], L, S)
        p = torch.sigmoid(model(inter, nq))
        m = valid & (j >= data["score_from"][sl].unsqueeze(1))
        ys.append(y[m]); ps.append(p[m])
        pos.append((data["start"][sl].unsqueeze(1) + j)[m])
        users.append(data["user"][sl].unsqueeze(1).expand_as(valid)[m])
    cat = lambda xs: torch.cat(xs).numpy()
    return cat(ys).astype(int), cat(ps), cat(pos), cat(users)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dkt")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--dim", type=int, default=64, help="SAKT embedding size")
    ap.add_argument("--heads", type=int, default=4, help="SAKT attention heads")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time-budget", type=float, default=150, help="pause after this many seconds")
    ap.add_argument("--fresh", action="store_true", help="ignore any saved state")
    a = ap.parse_args()
    arch = {"hidden": a.hidden, "layers": a.layers} if a.model == "dkt" else {"dim": a.dim, "heads": a.heads}
    hp = {**arch, "dropout": a.dropout, "lr": a.lr, "batch_size": a.bs, "seed": a.seed}
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    S = n_skills()
    train, val = load_split("train"), load_split("val")
    model = make_model(a.model, S, hp)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    CK.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    name = f"{a.model}_{a.tag}"
    state_f, final_f = CK / f"{name}_state.pt", CK / f"{name}.pt"
    if final_f.exists() and not a.fresh:
        print(f"{name} already finished (results/checkpoints/{name}.pt); use --fresh to retrain")
        return
    st = {"epoch": 0, "best_auc": -1.0, "best": None, "bad": 0, "hist": []}
    if state_f.exists() and not a.fresh:
        saved = torch.load(state_f, weights_only=False)
        model.load_state_dict(saved["model"]); opt.load_state_dict(saved["opt"]); st = saved["st"]
        print(f"resuming {name} at epoch {st['epoch']} (best val AUC {st['best_auc']:.4f})", flush=True)
    t0 = time.time()
    done = st["bad"] >= a.patience or st["epoch"] >= a.epochs
    while not done:
        e = st["epoch"] + 1
        t1 = time.time()
        loss = train_epoch(model, train, S, opt, a.bs, a.seed + e)
        y, p, _, _ = predict(model, val, S)
        m = evaluate(y, p)
        st["hist"].append({"epoch": e, "train_loss": loss, "val_auc": m["auc"], "val_rmse": m["rmse"],
                           "val_acc": m["accuracy"], "seconds": time.time() - t1})
        if m["auc"] > st["best_auc"]:
            st["best_auc"], st["bad"] = m["auc"], 0
            st["best"] = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            st["bad"] += 1
        st["epoch"] = e
        print(f"epoch {e:2d} loss {loss:.4f} val AUC {m['auc']:.4f} acc {m['accuracy']:.4f} "
              f"({time.time() - t1:.0f}s){' *' if st['bad'] == 0 else ''}", flush=True)
        done = st["bad"] >= a.patience or e >= a.epochs
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "st": st}, state_f)
        if not done and time.time() - t0 > a.time_budget:
            print(f"PAUSED after epoch {e}. Run the same command again to continue.", flush=True)
            return
    model.load_state_dict(st["best"])
    y, p, pos, user = predict(model, val, S)
    m = evaluate(y, p)
    log_result(a.model, "val", m, {**hp, "tag": a.tag, "epochs_run": st["epoch"]})
    torch.save({"model": model.state_dict(), "hp": hp, "n_skills": S}, final_f)
    (DATA / "preds").mkdir(exist_ok=True)
    np.savez_compressed(DATA / "preds" / f"val_{name}.npz", y=y, p=p, pos=pos, user=user)
    pd.DataFrame(st["hist"]).to_csv(LOGS / f"{name}.csv", index=False)
    print("FINISHED", name, {k: round(v, 4) for k, v in m.items() if isinstance(v, float)}, flush=True)


if __name__ == "__main__":
    main()
