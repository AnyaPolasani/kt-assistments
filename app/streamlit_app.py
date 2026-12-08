"""Small demo: build a student's answer history and see what the trained models predict next.

    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import DKT, SAKT  # noqa: E402

MAX_HISTORY = 199  # the models were trained on windows of 200 answers


@st.cache_resource
def load():
    info = json.loads((ROOT / "app" / "skills.json").read_text())
    models = {}
    for label, tag, cls in (("DKT", "dkt_default", DKT), ("SAKT", "sakt_combined", SAKT)):
        ck = torch.load(ROOT / "results" / "checkpoints" / f"{tag}.pt", map_location="cpu", weights_only=True)
        hp = ck["hp"]
        keys = ("hidden", "layers", "dropout") if cls is DKT else ("dim", "heads", "dropout")
        model = cls(ck["n_skills"], **{k: hp[k] for k in keys})
        model.load_state_dict(ck["model"])
        models[label] = model.eval()
    return info, models


@torch.no_grad()
def predict(model, history, next_skill, n_skills):
    """P(correct) on next_skill after the (skill, correct) pairs in history."""
    history = history[-MAX_HISTORY:]
    inter = torch.tensor([[s + n_skills * r for s, r in history]])
    # only the last output is used, so earlier query slots just repeat each following skill
    queries = torch.tensor([[s for s, _ in history[1:]] + [next_skill]])
    return float(torch.sigmoid(model(inter, queries))[0, -1])


st.set_page_config(page_title="Knowledge tracing demo")
info, models = load()
skills = {s["index"]: s for s in info["skills"]}
order = sorted(skills, key=lambda i: -skills[i]["train_answers"])
name = lambda i: skills[i]["name"]

st.title("Will the student get the next question right?")
st.caption("Models trained on the ASSISTments 2009-2010 skill-builder data. A class project, not a "
           "tool for judging real students.")
history = st.session_state.setdefault("history", [])

st.subheader("1. Add answers to the student's history")
skill = st.selectbox("Skill practised", order, format_func=name)
left, middle, right = st.columns(3)
if left.button("Answered correctly"):
    history.append((skill, 1))
if middle.button("Answered wrong"):
    history.append((skill, 0))
if right.button("Clear history"):
    history.clear()
if history:
    st.dataframe(pd.DataFrame([{"#": i + 1, "skill": name(s), "result": "correct" if r else "wrong"}
                               for i, (s, r) in enumerate(history)]), hide_index=True)

st.subheader("2. Predict the next answer")
target = st.selectbox("Skill of the next question", order, format_func=name, key="target")
if not history:
    st.info("Add at least one answer to get a prediction.")
else:
    cols = st.columns(3)
    for col, (label, model) in zip(cols, models.items()):
        col.metric(label, f"{predict(model, history, target, info['n_skills']):.0%}")
    cols[2].metric("Skill average", f"{skills[target]['train_correct_rate']:.0%}")
    st.caption("Skill average ignores the student's history: it is the share of training answers "
               "on this skill that were correct.")

st.subheader("Test set results")
table = pd.read_csv(ROOT / "results" / "final_test_table.csv")
st.dataframe(table[["model", "accuracy", "f1", "auc", "rmse"]], hide_index=True)
