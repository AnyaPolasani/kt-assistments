import numpy as np
import pandas as pd

from src.baselines import bkt_forward, history_features, scored_mask


def frame(correct):
    n = len(correct)
    return pd.DataFrame({"user_id": [1] * n + [2] * n, "skill": [0, 1] * n,
                         "correct": list(correct) * 2, "pos": list(range(n)) * 2})


def test_features_never_see_current_or_future_answers():
    a = [1, 0, 1, 1, 0, 1, 0, 0]
    base = history_features(frame(a))
    for i in range(len(a)):
        b = a.copy(); b[i] = 1 - b[i]
        changed = history_features(frame(b))
        assert np.allclose(base[:i + 1], changed[:i + 1])


def test_bkt_is_one_step_ahead():
    params = {0: (0.4, 0.1, 0.2, 0.1, 0.0), 1: (0.4, 0.1, 0.2, 0.1, 0.0)}
    a = [1, 1, 1, 1, 1, 1]
    b = [1, 1, 1, 1, 1, 0]
    pa, pb = bkt_forward(frame(a), params, 0.5), bkt_forward(frame(b), params, 0.5)
    assert np.allclose(pa[:6], pb[:6])
    assert abs(pa[0] - (0.4 * 0.9 + 0.6 * 0.2)) < 1e-12


def test_only_a_students_first_answer_is_not_scored():
    df = pd.DataFrame({"pos": np.arange(450)})
    m = scored_mask(df)
    assert not m[0] and m.sum() == 449


def test_bkt_survives_degenerate_parameters():
    # L=1, slip=0, guess=0 -> P(correct)=1 exactly; a wrong answer used to divide by zero
    params = {0: (1.0, 0.1, 0.0, 0.0, 0.0), 1: (0.0, 0.1, 0.0, 0.0, 0.0)}
    out = bkt_forward(frame([0, 1, 0, 1]), params, 0.5)
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()
