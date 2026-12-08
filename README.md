# Knowledge tracing on ASSISTments: do attention models beat simple baselines?

Final project for an ML club (presentation Dec 9).

## Goal and hypothesis
Predict whether a student answers their *next* question correctly from their answer history
(supervised binary classification).

> **Hypothesis:** Attention-based knowledge tracing (SAKT) will outperform logistic regression and BKT at
> predicting next-answer correctness, especially on students with longer histories. DKT will land in between.

## Data and assumptions
* ASSISTments 2009-2010 skill-builder data, corrected version (duplicates removed by the maintainers):
  https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010
  (Feng, Heffernan & Koedinger, 2009).
* Questions with several skills: in the corrected file these are one row with the tags joined by `_`
  (e.g. `2_37_70`). **Only the first tag is kept** (`2`), giving 111 skills.
* Rows with no skill ID (18.4% of the raw file) are dropped.
* **Only main problems are kept** (`original == 1`). Scaffolding sub-questions (`original == 0`, 20.6% of rows)
  are the guided steps shown after a wrong answer; dropping them keeps the task as "predict the next real
  problem" and stops models from just learning the platform's wrong-answer-then-easy-steps pattern.
* Rows are ordered per student by `order_id` (standard practice for this dataset; the file has no timestamp).
* **Student-level split** 70/15/15 with seed 42: no student appears in more than one split.
* Students with fewer than 5 interactions are dropped; deep-model sequences are overlapping windows of 200 answers (step 100); every answer except a student's first is scored once.
* Models are tuned on validation only; the test set is evaluated once at the end.

### Data after cleaning (seed 42, student-level split)
| split | students | interactions | % correct |
|---|---|---|---|
| train | 2,539 | 183,098 | 65.9 |
| val | 544 | 38,121 | 65.6 |
| test | 545 | 36,934 | 65.9 |

Raw file: 346,860 rows, 4,217 students. About two thirds of answers are correct, so a model that always
predicts "correct" already gets ~66% accuracy. That is why accuracy alone is not enough here.

## Models
Baselines: majority class, per-skill average, logistic regression, BKT. Deep models: DKT (LSTM), SAKT (attention).
Metrics: accuracy, F1, AUC, RMSE, confusion matrix.

## Reproduce
```
python -m venv ktenv && source ktenv/bin/activate && pip install -r requirements.txt
# put skill_builder_data_corrected.csv in data/raw/
python -m src.data
python -m src.baselines   # fits on train, scores validation
python -m src.plots
python -m src.train --model dkt
# SAKT settings used for the final model
python -m src.train --model sakt --tag combined --dim 128 --heads 8 --dropout 0.3   # repeat if it pauses
python -m src.final_eval --split test   # refuses if results.csv already has test rows
```

## Results
**Test set** (545 students never used for fitting or tuning, 36,389 predictions). Scored once, after all model choices
were fixed on validation.

| model | accuracy | F1 | AUC | RMSE |
|---|---|---|---|---|
| Majority class | 0.661 | 0.796 | 0.500 | 0.474 |
| Per-skill average | 0.667 | 0.794 | 0.614 | 0.464 |
| BKT (pyBKT) | 0.711 | 0.802 | 0.711 | 0.440 |
| Logistic regression (C=10) | 0.721 | 0.808 | 0.733 | 0.433 |
| SAKT (dim 128, 8 heads, dropout 0.3) | 0.714 | 0.801 | 0.728 | 0.436 |
| DKT (hidden 128, dropout 0.2) | **0.727** | **0.811** | **0.747** | **0.428** |

### Was the hypothesis right? Mostly not.
Differences in AUC with paired student-bootstrap 95% intervals:

* SAKT minus BKT: +0.017 (+0.010 to +0.024). SAKT does beat BKT.
* SAKT minus logistic regression: -0.005 (-0.012 to +0.001). No detectable difference.
* DKT minus SAKT: +0.019 (+0.014 to +0.024). DKT is best, not "in between".
* SAKT's advantage does **not** grow with longer histories. Against logistic regression it is flat or worse
  (-0.019 at 51-100 previous answers); DKT's lead over logistic regression is about the same (+0.011 to +0.014)
  at every history length.

This is one dataset, one seed and a single-block SAKT, so it does not show that attention is worse in general.

![AUC by history length](results/figures/history_test.png)
![Confusion matrices](results/figures/confusion_test.png)

All models are much better at spotting right answers than wrong ones: at a 0.5 threshold DKT catches 88% of correct
answers but only 42% of wrong ones.

**Validation** (used for all choices, 37,577 predictions): logistic regression 0.732, BKT 0.713, SAKT 0.729,
DKT 0.750 AUC. BKT note: 19 of the 109 fitted skills have a guess or slip rate above 0.5, a known BKT
identifiability problem.

### Hyperparameter tuning (validation only, one setting changed at a time)
DKT: hidden size 32/64/128/256, dropout 0.1/0.2/0.3, learning rate 3e-4 to 1e-2. Validation AUC stayed between
0.742 and 0.750; the default was best.
SAKT: embedding size 32-256, heads 2/4/8, dropout 0.1/0.2/0.3, learning rate 3e-4 to 1e-2. Validation AUC stayed between
0.720 and 0.728; combining the best settings gave 0.729.
Plots: `results/figures/sweep_dkt.png`, `results/figures/sweep_sakt.png`; table: `results/sweeps.csv`.

### Sanity checks
Tests prove that changing an answer never changes the predictions for that answer or earlier ones (both deep models),
that baseline features use only earlier answers, and that every answer is scored exactly once. Both deep models can
memorise a 12-window sample (loss near zero), so the code is not broken.

Label-shuffle check (`python -m src.shuffle_check`): DKT trained for 3 epochs on shuffled training answers scores
0.52 validation AUC, close to chance (0.5), compared with 0.75 on real answers.

## Conclusions
**What we found.** On unseen students, DKT (LSTM) was the best model (AUC 0.747), 0.014 above logistic regression
(CI +0.009 to +0.019). Tuned SAKT (attention) beat BKT but was statistically even with logistic regression, and DKT
beat SAKT by 0.019. The hypothesis (SAKT best, especially on long histories) was not supported. Hyperparameter tuning
barely mattered (DKT validation AUC 0.742-0.750, SAKT 0.720-0.729): the gaps between model families are larger than
the gaps between settings.

**Challenges.** The raw data had string composite skill ids and 18% missing skills; one student's long history had to
be split into overlapping windows without scoring any answer twice or leaking the future; the BKT forward pass divided
by zero on a degenerate fitted skill (fixed with a clipped denominator and a test); the CPU-only laptop forced
resumable training; and with a tight deadline the test set had to be scored exactly once (enforced in code).

**What we learned.** A strong, leak-free logistic regression is hard to beat by much; every gain must be checked with
paired confidence intervals, not just a higher number; and causality and shuffled-label checks catch bugs that a good
score hides.

**Limitations.** One dataset, one seed, one attention block, scaffolding questions excluded, only the first skill tag per
question kept. Models are good at spotting right answers (88% recall) but weak on wrong ones (42%). Predictions are
correlations from past answers, not proof of what a student knows.

**Future work.** Several seeds; deeper or pre-norm SAKT, AKT or other attention variants; use question text and
difficulty; calibration of probabilities; test on ASSISTments 2012 or EdNet.

**Real-world use.** Predicting a student's chance of getting the next item right can drive adaptive practice (pick
questions at the right difficulty), flag students who may need help, and tell teachers which skills are weak. Because it
affects students, it should support a teacher, not grade or label a student on its own.

## Demo
```
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

