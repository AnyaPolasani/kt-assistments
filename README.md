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
* Questions with several skill tags: **only the first tag is kept** (one row per question).
* **Student-level split** 70/15/15 with seed 42: no student appears in more than one split.
* Students with fewer than 5 interactions are dropped; sequences are cut into windows of 100.
* Models are tuned on validation only; the test set is evaluated once at the end.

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
