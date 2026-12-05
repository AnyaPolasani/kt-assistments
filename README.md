# Knowledge tracing on ASSISTments: do attention models beat simple baselines?

**Status: in progress (final project for an ML club, presentation Dec 9).**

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
```

## Results
**Validation** results (37,577 predictions each). The test set has not been scored yet; it will be scored once, at the end.

| model | accuracy | F1 | AUC | RMSE |
|---|---|---|---|---|
| Majority class | 0.658 | 0.794 | 0.500 | 0.474 |
| Per-skill average | 0.665 | 0.791 | 0.625 | 0.463 |
| BKT (pyBKT) | 0.709 | 0.800 | 0.713 | 0.441 |
| Logistic regression (C=10) | 0.717 | 0.805 | 0.732 | 0.435 |
| SAKT (dim 128, 8 heads, dropout 0.3) | 0.711 | 0.800 | 0.729 | 0.437 |
| DKT (hidden 128, dropout 0.2) | 0.727 | 0.810 | 0.750 | 0.429 |

Paired student-bootstrap 95% intervals on the AUC difference (validation): DKT minus logistic regression is
+0.018 (+0.014 to +0.022) and the gap is similar at every history length. Tuned SAKT minus logistic regression
is -0.004 (-0.008 to +0.001): statistically even with logistic regression, and clearly below DKT (`python -m src.compare`).
BKT note: 19 of the 109 fitted skills have a guess or slip rate above 0.5, a known BKT identifiability problem.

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
