import numpy as np

from src.evaluate import auc_diff_ci, bucket_report, evaluate


def synthetic(n_users=300, n_pred=120, seed=0):
    rng = np.random.default_rng(seed)
    user = np.repeat(np.arange(n_users), n_pred)
    pos = np.tile(np.arange(n_pred), n_users)
    y = (rng.random(len(user)) < 0.65).astype(int)
    good = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, len(y)), 0, 1)
    return y, good, rng.random(len(y)), pos, user


def test_evaluate_perfect_and_majority():
    y = np.array([1, 1, 1, 0, 0])
    m = evaluate(y, y.astype(float))
    assert m["accuracy"] == 1 and m["auc"] == 1 and m["rmse"] == 0 and (m["tn"], m["tp"]) == (2, 3)
    m = evaluate(y, np.full(5, 0.9))               # "always correct" baseline
    assert abs(m["accuracy"] - 0.6) < 1e-9 and m["tn"] == 0 and m["fp"] == 2


def test_bucket_counts_and_ci():
    y, good, _, pos, user = synthetic()
    rows = bucket_report(y, good, pos, user, n_boot=100)
    assert sum(r["n_pred"] for r in rows) == int((pos >= 1).sum())     # every prediction in one bucket
    assert [r["bucket"] for r in rows] == ["1-10", "11-25", "26-50", "51-100", "101+"]
    for r in rows:
        assert r["ci_low"] <= r["auc"] <= r["ci_high"] and r["auc"] > 0.7
    perfect = bucket_report(y, y.astype(float), pos, user, n_boot=20)
    assert all(abs(r["auc"] - 1) < 1e-9 for r in perfect)


def test_paired_difference():
    y, good, rand, pos, user = synthetic()
    same = auc_diff_ci(y, good, good, pos, user, n_boot=50)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    better = auc_diff_ci(y, good, rand, pos, user, lo=1, n_boot=100)
    assert better["diff"] > 0.2 and better["ci_low"] > 0
