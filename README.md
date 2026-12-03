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
* Students with fewer than 5 interactions are dropped; deep-model sequences are cut into windows of 200 answers.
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
```

## Results
_To be filled in as experiments finish._
