import torch

from src.models import DKT, SAKT
from src.train import prepare


def batch(S=6, B=5, T=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, S, (B, T), generator=g)
    r = torch.randint(0, 2, (B, T), generator=g)
    return q, r, torch.full((B,), T)


def test_prepare_shifts_inputs_and_targets():
    S = 6
    q, r, L = batch(S)
    inter, nq, y, valid, j = prepare(q, r, L, S)
    assert inter.shape == (5, 29) and valid.all()
    assert (inter[:, 0] == q[:, 0] + S * r[:, 0]).all()      # input 0 = answer 0
    assert (nq == q[:, 1:]).all() and (y == r[:, 1:].float()).all()   # target 0 = answer 1


def test_dkt_cannot_see_the_answer_it_predicts():
    """Flipping answer t may change predictions for answers > t, never for answers <= t."""
    S = 6
    torch.manual_seed(0)
    model = DKT(S, hidden=16, dropout=0.3).eval()
    q, r, L = batch(S)
    base = model(*prepare(q, r, L, S)[:2])
    for t in (3, 10, 20):
        r2 = r.clone(); r2[:, t] = 1 - r2[:, t]
        out = model(*prepare(q, r2, L, S)[:2])
        # column c predicts answer c+1 from answers 0..c: columns < t must be identical
        assert torch.allclose(base[:, :t], out[:, :t])
        assert not torch.allclose(base[:, t:], out[:, t:])    # the test is sensitive to real changes


def test_padding_is_ignored():
    S = 6
    torch.manual_seed(0)
    model = DKT(S, hidden=16).eval()
    q, r, L = batch(S, B=2, T=20)
    qp = torch.cat([q, torch.full((2, 10), -1)], 1); rp = torch.cat([r, torch.full((2, 10), -1)], 1)
    a = model(*prepare(q, r, L, S)[:2])
    b = model(*prepare(qp, rp, L, S)[:2])[:, :19]
    assert torch.allclose(a, b, atol=1e-6)


def test_sakt_cannot_see_the_answer_it_predicts():
    S = 6
    torch.manual_seed(0)
    model = SAKT(S, dim=16, heads=2, dropout=0.3).eval()
    q, r, L = batch(S)
    base = model(*prepare(q, r, L, S)[:2])
    for t in (3, 10, 20):
        r2 = r.clone(); r2[:, t] = 1 - r2[:, t]
        out = model(*prepare(q, r2, L, S)[:2])
        assert torch.allclose(base[:, :t], out[:, :t], atol=1e-6)     # earlier predictions unchanged
        assert not torch.allclose(base[:, t:], out[:, t:])            # later ones do react


def test_sakt_padding_is_ignored():
    S = 6
    torch.manual_seed(0)
    model = SAKT(S, dim=16, heads=2).eval()
    q, r, L = batch(S, B=2, T=20)
    qp = torch.cat([q, torch.full((2, 10), -1)], 1); rp = torch.cat([r, torch.full((2, 10), -1)], 1)
    a = model(*prepare(q, r, L, S)[:2])
    b = model(*prepare(qp, rp, L, S)[:2])[:, :19]
    assert torch.allclose(a, b, atol=1e-5)
