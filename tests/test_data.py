import numpy as np
import pandas as pd

from src.data import (MAX_LEN, PAD, assert_disjoint, build_sequences, build_windows, clean,
                      split_users)


def tiny():
    # user 1: 6 rows, order_id 12 has two skill tags (7 then 9) -> keep skill 7 only
    # user 2: only 3 rows -> dropped by min_len=5
    # user 3: 5 rows, listed out of order in the file -> must be sorted by order_id
    rows = [
        (1, 10, 5, 1), (1, 11, 6, 0), (1, 12, 7, 1), (1, 12, 9, 1), (1, 13, "5_375", 0),
        (1, 14, 6, 1), (1, 15, 7, 1),
        (2, 20, 5, 1), (2, 21, 5, 0), (2, 22, 5, 1),
        (3, 34, 8, 1), (3, 30, 8, 0), (3, 32, 9, 1), (3, 31, 8, 1), (3, 33, 9, 0),
        (4, 40, np.nan, 1), (4, 41, 5, 3),                      # missing skill / bad label
    ]
    return pd.DataFrame(rows, columns=["user_id", "order_id", "skill_id", "correct"])


def test_clean_rules():
    df, stats, skill_map = clean(tiny())
    assert set(df.user_id) == {1, 3}                      # user 2 too short, user 4 invalid
    assert not df.duplicated(["user_id", "order_id"]).any()
    u1 = df[df.user_id == 1]
    assert len(u1) == 6                                   # 7 raw rows - 1 duplicate tag
    assert u1.loc[u1.order_id == 12, "skill_id"].item() == 7   # FIRST tag kept
    for _, g in df.groupby("user_id"):
        assert g.order_id.is_monotonic_increasing         # chronological per student
    assert sorted(skill_map.values()) == list(range(len(skill_map)))
    # composite id "5_375" is reduced to its first tag "5" (same skill code as order 10)
    assert u1.loc[u1.order_id == 13, "skill"].item() == u1.loc[u1.order_id == 10, "skill"].item()


def test_composite_mode_keeps_combinations_separate():
    df, _, skill_map = clean(tiny(), skill_mode="composite")
    u1 = df[df.user_id == 1]
    assert u1.loc[u1.order_id == 13, "skill"].item() != u1.loc[u1.order_id == 10, "skill"].item()
    assert "5_375" in skill_map


def test_split_is_by_student_and_complete():
    users = list(range(1000))
    s = split_users(users)
    assert_disjoint(s)
    assert sorted(s["train"] + s["val"] + s["test"]) == users
    assert abs(len(s["train"]) - 700) <= 1 and abs(len(s["val"]) - 150) <= 1
    assert split_users(users) == s                        # deterministic (seed 42)


def test_sequences_reconstruct_students_exactly():
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 30):
        for i in range(int(rng.integers(5, 250))):
            rows.append((u, u * 1000 + i, int(rng.integers(0, 12)), int(rng.integers(0, 2))))
    df, stats, _ = clean(pd.DataFrame(rows, columns=["user_id", "order_id", "skill_id", "correct"]))
    seq = build_sequences(df)
    assert seq["q"].shape[1] == MAX_LEN and (seq["length"] <= MAX_LEN).all()
    for uid, g in df.groupby("user_id"):
        idx = np.where(seq["user"] == uid)[0]
        assert (seq["start"][idx] == np.arange(len(idx)) * MAX_LEN).all()
        q = np.concatenate([seq["q"][i, :seq["length"][i]] for i in idx])
        r = np.concatenate([seq["r"][i, :seq["length"][i]] for i in idx])
        # a trailing window of 1 interaction is dropped (no "next" to predict)
        assert (q == g.skill.to_numpy()[:len(q)]).all() and (r == g.correct.to_numpy()[:len(r)]).all()
        assert len(g) - len(q) <= 1
    pad = seq["q"] == PAD
    assert ((seq["r"] == PAD) == pad).all()               # padding is consistent
    assert set(np.unique(seq["r"][~pad])) <= {0, 1}


def test_overlapping_windows_score_every_answer_once_with_context():
    rng = np.random.default_rng(1)
    rows = []
    for u in range(1, 25):
        for i in range(int(rng.integers(5, 700))):
            rows.append((u, u * 1000 + i, int(rng.integers(0, 12)), int(rng.integers(0, 2))))
    df, _, _ = clean(pd.DataFrame(rows, columns=["user_id", "order_id", "skill_id", "correct"]))
    w = build_windows(df)
    assert w["q"].shape[1] == MAX_LEN and (w["length"] <= MAX_LEN).all()
    for uid, g in df.groupby("user_id"):
        q, r, n = g.skill.to_numpy(), g.correct.to_numpy(), len(g)
        scored = []
        for i in np.where(w["user"] == uid)[0]:
            s, L, f = w["start"][i], w["length"][i], w["score_from"][i]
            assert (w["q"][i, :L] == q[s:s + L]).all() and (w["r"][i, :L] == r[s:s + L]).all()
            assert f == 1 or f >= MAX_LEN // 2          # later windows only score with >= 100 answers of context
            scored += list(range(s + f, s + L))
        assert sorted(scored) == list(range(1, n))      # every answer but the first, exactly once
