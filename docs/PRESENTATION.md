# Presentation guide (Dec 9) - maps to the club rubric

## Slide outline (about 8 slides)
1. **Premise.** Knowledge tracing: predict whether a student gets the next question right from their history. Why it matters: adaptive tutoring.
2. **Data and assumptions.** ASSISTments 2009-10 skill builder; main problems only; first skill tag kept; 2,539/544/545 students (train/val/test); split by student so nobody is in two splits; about 66% of answers correct.
3. **Hypothesis.** SAKT > logistic regression and BKT, especially on long histories; DKT in between.
4. **Models, pros and cons.**
   - Majority / per-skill average: sanity floors.
   - Logistic regression: fast, interpretable, hand-made history features; cannot learn order patterns.
   - BKT: classic, one skill at a time, easy to explain; fitted guess/slip can be nonsense (19 of 109 skills above 0.5).
   - DKT (LSTM): compresses history into a hidden state; learns cross-skill effects; harder to interpret.
   - SAKT (attention): looks at the most relevant past answers; parallel to train; needs more data to shine.
5. **Results.** Table of accuracy / F1 / AUC / RMSE; DKT best (0.747 AUC). Confusion matrix figure.
6. **Tuning.** Sweep plots (`sweep_dkt.png`, `sweep_sakt.png`): tuning moved AUC by under 0.01.
7. **History length.** `history_test.png`: DKT leads at every length; SAKT does not pull ahead on long histories.
8. **Conclusions.** Challenges, learnings, limitations, future work, real-world use.

## Speaker notes (key lines)
- "AUC is the chance the model ranks a random correct answer above a random wrong one: 0.5 is guessing, 1.0 is perfect."
- "Accuracy looks high for everyone because 66% of answers are correct; the majority class already gets 0.66. That is why we also report F1, AUC and a confusion matrix."
- "We scored the test set once, after choosing everything on validation. The code refuses to run it twice."
- "Our hypothesis was wrong, and that is a real result: DKT beat SAKT and logistic regression, SAKT tied logistic regression."

## Likely questions
- **Why is DKT better than SAKT here?** Skill-level data with short, repetitive sequences suits a recurrent state; SAKT has more parameters and one attention block. Other replications also find DKT ahead on ASSISTments 2009. We did not test the reason.
- **Is a 0.014 AUC gain meaningful?** The paired bootstrap interval excludes zero (+0.009 to +0.019), so it is real on this data, but modest.
- **How do you know there is no leakage?** Student-level split; features use only earlier answers; tests show changing an answer never changes earlier predictions; training on shuffled answers gives about 0.52 AUC.
- **Why do the baselines get worse on long histories?** Long histories are mostly a few students repeating hard skills; fewer students (93 in the 101+ bucket), so intervals are wide. We did not test this further.
- **Why only the first skill tag?** Simplicity; some questions have several tags (future work).
- **Would you deploy it?** As a teacher aid, not for grading.

## 2-minute interview version
"I built a knowledge tracing pipeline on 300k ASSISTments answers: predict if a student gets the next question right. I compared majority, per-skill average, BKT, logistic regression with leak-free history features, an LSTM (DKT) and attention (SAKT) with a student-level split and one-time test scoring. My hypothesis that attention would win was wrong: DKT was best at 0.747 AUC, +0.014 over logistic regression with a bootstrap CI excluding zero, and SAKT tied logistic regression. I wrote causality tests, a label-shuffle check, and a guard so the test set could not be reused. What I learned is to trust paired confidence intervals and strong simple baselines over a fancier model."
