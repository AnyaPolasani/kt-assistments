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


class SAKT(nn.Module):
    """Self-Attentive Knowledge Tracing: the skill asked next is the attention QUERY; the keys and
    values are all earlier (skill, correct) answers plus their position. A causal mask stops every
    step from attending to a later answer, so the target answer is never visible."""

    def __init__(self, n_skills, dim=64, heads=4, dropout=0.2, max_len=200):
        super().__init__()
        self.inter_emb = nn.Embedding(2 * n_skills + 1, dim, padding_idx=2 * n_skills)
        self.q_emb = nn.Embedding(n_skills, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(dim, 1)

    def forward(self, inter, next_q):
        T = inter.size(1)
        kv = self.inter_emb(inter) + self.pos_emb(torch.arange(T, device=inter.device))
        qy = self.q_emb(next_q)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=inter.device), diagonal=1)
        a, _ = self.attn(qy, kv, kv, attn_mask=causal, need_weights=False)   # True = may not attend
        x = self.ln1(qy + self.drop(a))
        x = self.ln2(x + self.drop(self.ffn(x)))
        return self.out(x).squeeze(-1)
