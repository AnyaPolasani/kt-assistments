"""Deep knowledge tracing models. Every model predicts the correctness of answer j+1 from
answers 0..j (and the skill of answer j+1), so inputs never contain the label being predicted."""
from __future__ import annotations

import torch
import torch.nn as nn


class DKT(nn.Module):
    """Deep Knowledge Tracing: an LSTM reads (skill, correct) pairs one at a time and, at every
    step, outputs a logit of success for EVERY skill; we read off the skill asked next."""

    def __init__(self, n_skills, hidden=128, dropout=0.2, layers=1):
        super().__init__()
        self.n_skills = n_skills
        self.emb = nn.Embedding(2 * n_skills + 1, hidden, padding_idx=2 * n_skills)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_skills)

    def forward(self, inter, next_q):
        """inter: (B,T) interaction ids of answers 0..T-1; next_q: (B,T) skill asked at step+1."""
        h, _ = self.lstm(self.emb(inter))
        logits = self.out(self.drop(h))                              # (B, T, n_skills)
        return logits.gather(2, next_q.unsqueeze(-1)).squeeze(-1)    # (B, T)
