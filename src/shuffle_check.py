"""Leakage check: train DKT on SHUFFLED training answers, then score real validation answers.
With nothing to learn, validation AUC should sit near 0.5. Never opens the test split.

    python -m src.shuffle_check
"""
import torch

from src.evaluate import evaluate
from src.train import load_split, make_model, n_skills, predict, train_epoch

torch.manual_seed(42)
S, train, val = n_skills(), load_split("train"), load_split("val")
real = train["q"] >= 0
answers = train["r"][real]
train["r"] = train["r"].clone()
train["r"][real] = answers[torch.randperm(len(answers))]
model = make_model("dkt", S, {"hidden": 128, "layers": 1, "dropout": 0.2})
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(1, 4):
    loss = train_epoch(model, train, S, opt, 32, 42 + epoch)
    y, p, _, _ = predict(model, val, S)
    print(f"epoch {epoch} loss {loss:.4f} val AUC {evaluate(y, p)['auc']:.4f}", flush=True)
