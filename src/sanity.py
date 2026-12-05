"""Sanity check: a correct model must be able to memorise a tiny training set (loss -> ~0).
If it cannot, there is a bug in the model or the data shifting.   python -m src.sanity dkt"""
import sys

import torch
import torch.nn.functional as F

from src.train import load_split, make_model, n_skills, prepare

name = sys.argv[1] if len(sys.argv) > 1 else "dkt"
torch.manual_seed(0)
S, tr = n_skills(), load_split("train")
sub = {k: v[:12] for k, v in tr.items()}
T = int(sub["length"].max())
hp = {"hidden": 128, "layers": 1, "dim": 64, "heads": 4, "dropout": 0.0}
model = make_model(name, S, hp)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
inter, nq, y, valid, _ = prepare(sub["q"][:, :T], sub["r"][:, :T], sub["length"], S)
first = None
for step in range(1, 301):
    model.train()
    loss = F.binary_cross_entropy_with_logits(model(inter, nq)[valid], y[valid])
    opt.zero_grad(); loss.backward(); opt.step()
    first = first if first is not None else loss.item()
    if step in (1, 100, 200, 300):
        print(f"step {step:3d} loss {loss.item():.4f}")
print(f"{name}: loss {first:.3f} -> {loss.item():.3f} on {len(sub['q'])} windows,",
      "PASS" if loss.item() < 0.15 else "FAIL (cannot memorise: look for a bug)")
