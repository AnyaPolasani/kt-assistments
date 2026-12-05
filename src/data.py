"""Cleaning, student-level splitting and sequence building for the
ASSISTments 2009-2010 corrected skill-builder data.

Project decisions (also in README):
  * Questions tagged with several skills: in the corrected file they are ONE row whose
    skill_id joins the tags with "_" (e.g. "2_37_70"). We keep the FIRST tag only
    ("2"). Use --skill-mode composite to treat each combination as its own skill.
  * We split by STUDENT (70/15/15, seed 42), never by row, so a student's
    answers can't appear in both training and evaluation data.
  * Only MAIN problems are kept (original == 1); scaffolding sub-questions are dropped
    (--include-scaffolding keeps them).
  * Sequences are chunked into OVERLAPPING windows of MAX_LEN answers, step MAX_LEN/2 (see build_windows).

Run:  python -m src.data --raw data/raw/skill_builder_data_corrected.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAX_LEN = 200
MIN_LEN = 5
SEED = 42
PAD = -1
FRACS = (0.70, 0.15, 0.15)
KEEP_COLS = ["order_id", "user_id", "skill_id", "skill_name", "correct",
             "original", "attempt_count", "ms_first_response"]
SPLITS = ("train", "val", "test")


def load_raw(path):
    # The corrected file is not UTF-8; ISO-8859-15 is what the data page's users report.
    return pd.read_csv(path, encoding="ISO-8859-15",
                       usecols=lambda c: c in KEEP_COLS, low_memory=False)


def clean(df, original_only=False, min_len=MIN_LEN, skill_mode="first"):
    """Return (clean_df, stats, skill_map). Every dropped-row count is recorded."""
    stats = {"raw_rows": int(len(df))}
    df = df.dropna(subset=["user_id", "order_id", "skill_id", "correct"]).copy()
    stats["after_dropna"] = int(len(df))
    df = df[df["correct"].isin([0, 1])]
    stats["after_valid_correct"] = int(len(df))
    if original_only and "original" in df.columns:
        df = df[df["original"] == 1]
        stats["after_original_only"] = int(len(df))
    for c in ("user_id", "order_id", "correct"):
        df[c] = df[c].astype(np.int64)
    sid = df["skill_id"].astype("string").str.replace(r"\.0$", "", regex=True)
    stats["rows_with_composite_skill"] = int(sid.str.contains("_").sum())
    stats["n_skill_ids_raw"] = int(sid.nunique())
    df["skill_tag"] = sid.str.split("_").str[0] if skill_mode == "first" else sid
    # Safety net: one row per question (a no-op on the corrected file, which has no duplicates).
    df = df.sort_values(["user_id", "order_id"], kind="mergesort")
    df = df.drop_duplicates(subset=["user_id", "order_id"], keep="first")
    stats["after_first_skill_tag"] = int(len(df))
    codes, uniques = pd.factorize(df["skill_tag"], sort=True)
    df["skill"] = codes.astype(np.int64)
    skill_map = {str(orig): int(i) for i, orig in enumerate(uniques)}
    n_int = df.groupby("user_id")["skill"].transform("size")
    df = df[n_int >= min_len]
    stats["after_min_len"] = int(len(df))
    stats["n_users"] = int(df["user_id"].nunique())
    stats["n_skills"] = int(len(skill_map))
    return df.reset_index(drop=True), stats, skill_map


def split_users(user_ids, seed=SEED, fracs=FRACS):
    users = np.array(sorted(set(int(u) for u in user_ids)))
    np.random.default_rng(seed).shuffle(users)
    n = len(users)
    a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
    out = {"train": users[:a].tolist(), "val": users[a:b].tolist(), "test": users[b:].tolist()}
    assert_disjoint(out)
    return out


def assert_disjoint(split):
    s = {k: set(v) for k, v in split.items()}
    assert not (s["train"] & s["val"]), "train/val share students"
    assert not (s["train"] & s["test"]), "train/test share students"
    assert not (s["val"] & s["test"]), "val/test share students"


def build_sequences(df, max_len=MAX_LEN):
    """One row per window of <= max_len consecutive interactions of one student."""
    Q, R, L, U, ST = [], [], [], [], []
    for uid, g in df.groupby("user_id", sort=False):
        q, r = g["skill"].to_numpy(), g["correct"].to_numpy()
        for s in range(0, len(q), max_len):
            qq, rr = q[s:s + max_len], r[s:s + max_len]
            if len(qq) < 2:          # need at least one (history, next) pair
                continue
            Q.append(qq); R.append(rr); L.append(len(qq)); U.append(uid); ST.append(s)
    n = len(Q)
    q_pad = np.full((n, max_len), PAD, dtype=np.int64)
    r_pad = np.full((n, max_len), PAD, dtype=np.int64)
    for i, (qq, rr) in enumerate(zip(Q, R)):
        q_pad[i, :len(qq)] = qq
        r_pad[i, :len(rr)] = rr
    # start = index of the window's first answer in the student's full history, so the number of
    # prior answers for prediction j of a window is start + j (used for history-length buckets).
    return {"q": q_pad, "r": r_pad, "length": np.array(L), "user": np.array(U), "start": np.array(ST)}


def build_windows(df, max_len=MAX_LEN, step=None):
    """Overlapping windows for the deep models.

    Window k holds answers [k*step, k*step + max_len) of one student. Every answer except a
    student's first is SCORED by exactly one window: window 0 scores indices 1.., later windows
    score only their second half (index >= step), so every scored answer has at least `step`
    earlier answers to read. Training may use all positions >= 1 of every window.
    `start` = index of the window's first answer in the student's full history, so the number of
    prior answers for index j of a window is start + j.
    """
    step = step or max_len // 2
    Q, R, L, U, ST, SF = [], [], [], [], [], []
    for uid, g in df.groupby("user_id", sort=False):
        q, r = g["skill"].to_numpy(), g["correct"].to_numpy()
        n, k = len(q), 0
        while True:
            s, first = k * step, (1 if k == 0 else step)
            if n < 2 or s + first > n - 1:
                break
            e = min(s + max_len, n)
            Q.append(q[s:e]); R.append(r[s:e]); L.append(e - s); U.append(uid); ST.append(s); SF.append(first)
            k += 1
    n_w = len(Q)
    q_pad = np.full((n_w, max_len), PAD, dtype=np.int64)
    r_pad = np.full((n_w, max_len), PAD, dtype=np.int64)
    for i, (qq, rr) in enumerate(zip(Q, R)):
        q_pad[i, :len(qq)] = qq
        r_pad[i, :len(rr)] = rr
    return {"q": q_pad, "r": r_pad, "length": np.array(L), "user": np.array(U),
            "start": np.array(ST), "score_from": np.array(SF)}


def run(raw, out, original_only=True, skill_mode="first"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df, stats, skill_map = clean(load_raw(raw), original_only=original_only, skill_mode=skill_mode)
    split = split_users(df["user_id"].unique())
    meta = {"seed": SEED, "max_len": MAX_LEN, "min_len": MIN_LEN, "fracs": FRACS,
            "original_only": original_only, "skill_mode": skill_mode, "cleaning": stats, "splits": {}}
    for name in SPLITS:
        part = df[df["user_id"].isin(set(split[name]))]
        part.to_parquet(out / f"{name}.parquet", index=False)
        seq = build_windows(part)
        assert seq["q"].max() < stats["n_skills"]
        np.savez_compressed(out / f"{name}_win.npz", **seq)
        meta["splits"][name] = {"users": len(split[name]), "interactions": int(len(part)),
                                "windows": int(len(seq["length"])),
                                "pct_correct": round(float(part["correct"].mean()), 4)}
    (out / "split_users.json").write_text(json.dumps(split))
    (out / "skill_map.json").write_text(json.dumps(skill_map))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/skill_builder_data_corrected.csv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--include-scaffolding", action="store_true",
                    help="also keep scaffolding sub-questions (original==0); default is main problems only")
    ap.add_argument("--skill-mode", choices=["first", "composite"], default="first")
    a = ap.parse_args()
    print(json.dumps(run(a.raw, a.out, not a.include_scaffolding, a.skill_mode), indent=2))
