# Presentation script (Dec 9)
About 10 minutes at a relaxed pace. Each section matches one slide; the same text is in the deck's speaker notes.

## Slide 1: Can attention predict a student’s next answer?

Hi everyone, I’m Anya. My project is about a question every teacher and tutoring app cares about: if we look at the questions a student has already answered, can we predict whether they will get the next one right? I tested that on real student data from the ASSISTments tutoring system, and I compared simple models against a deep learning model and an attention model. I’ll walk through the premise, the models, the results and what I took away. One spoiler: my hypothesis turned out to be wrong, and I think that is the most interesting part.

## Slide 2: Knowledge tracing: will the student get the next question right?

The problem is called knowledge tracing. A student practices math problems online, and after each answer we want a probability that they will get the next question right. That matters because a tutoring system can use it to pick the next problem at the right level, or tell a teacher who is struggling with which skill. My goal was practical: build a fair comparison of simple and advanced models on exactly the same data, and find out whether the fancier ones are really better.

## Slide 3: ASSISTments 2009–10: real student answers from an online math tutor

The data is the ASSISTments 2009 to 2010 skill-builder dataset, which is real student answers from an online math tutor. After cleaning I had about 3,600 students, 109 skills and 258,000 answers, and about two-thirds of answers are correct. Here are my assumptions. I only used the main problems, not the scaffolding hint questions, because that is a different kind of task. Many questions have several skill tags, and I kept the first one to keep things simple. The most important decision is that I split by student: 70 percent train, 15 percent validation, 15 percent test, so no student appears in two sets. Otherwise a model could memorize a student and look better than it really is. And each answer is predicted only from earlier answers, so there is no peeking at the future.

## Slide 4: Attention-based knowledge tracing (SAKT) will outperform logistic regression and BKT at predicting next-answer correctness, especially on students with longer histories. DKT will land in between.

Before running anything I wrote down my hypothesis: attention-based knowledge tracing, called SAKT, will beat logistic regression and BKT at predicting the next answer, especially for students with long histories, and DKT, the LSTM, would land in between. My reasoning was that attention can look directly at the most relevant earlier answer, while the other models have to squeeze the whole history into a summary. Keep this in mind, because we will check it at the end.

## Slide 5: Supervised binary classification

Quickly, what kind of machine learning is this? It is supervised classification. Supervised because every training answer comes with the true label, correct or wrong. Classification because what we predict is one of two classes, not a number. The models output a probability of correct, and we use a 0.5 cut-off for accuracy, F1 and the confusion matrix. For that reason I did not use R squared, which is for regression. I used accuracy, F1, AUC, RMSE on the probabilities, and the confusion matrix. One thing to keep in mind: about 66 percent of answers are correct, so even always guessing correct gets 66 percent accuracy. That is why I added AUC and F1, and why the majority-class baseline matters.

## Slide 6: Four real models, plus two sanity floors

Here are the models. At the bottom are two sanity floors: always predict correct, and predict the average for each skill. Then four real models. Logistic regression uses hand-built history features, like how often the student got this skill right recently. It is fast and easy to explain, but it only sees the summary features I invented. BKT, Bayesian knowledge tracing, is the classic education model: each skill is a hidden learned or not-learned state, with guess and slip probabilities. It is very interpretable, but it treats skills as independent, and its fitted guess and slip rates can be nonsense. In my fit, 19 of the 109 skills had a rate above 0.5. DKT is an LSTM that reads the answer sequence and keeps a memory of what the student knows across all skills. It is flexible, but it is a black box. SAKT uses attention, so for each new question it looks back and weights the past answers that matter most. It is parallel and can reach far back, but it needs more data, and my version has a single attention block.

## Slide 7: Decided on validation data, before the test set was touched

How did I choose the final model? Everything was decided on the validation set, never on the test set. DKT scored 0.750 AUC on validation, logistic regression 0.732, SAKT 0.729 after tuning, and BKT 0.713. DKT was also best on validation accuracy, F1 and RMSE, so I locked it as my final model before touching test. I keep logistic regression in the story because it is the honest baseline: if a deep model cannot beat it, the extra complexity is not worth it. And I scored the test set exactly once. My code refuses to run it a second time.

## Slide 8: DKT is best: 72.7% accuracy and 0.747 AUC

Here are the test results on 545 students the models never saw, 36,389 predictions. DKT is best on every metric: 72.7 percent accuracy, F1 of 0.811, AUC of 0.747 and RMSE of 0.428, where lower is better. Compared with logistic regression it is only 1.4 points higher in AUC, but a student-level bootstrap says that gap is real, with a 95 percent interval from 0.009 to 0.019. Tuned SAKT is statistically tied with logistic regression, slightly below it, and it does beat BKT. And remember the majority baseline gets 66 percent accuracy, so the accuracy numbers look close, but AUC separates the models better.

## Slide 9: DKT catches 88% of correct answers but only 42% of wrong ones

This is the confusion matrix, my second extra metric. Rows are the truth, columns are the prediction. The majority class model predicts everything as correct. DKT catches 88 percent of the correct answers, but only 42 percent of the wrong ones. That is a real limitation: the models lean optimistic, because two out of three answers are correct and wrong answers are harder to predict. For a tutoring app the wrong answers are exactly the ones we care about, so that is something to improve.

## Slide 10: Tuning moved validation AUC only between 0.742 and 0.750

Now hyperparameter tuning. For DKT I changed one setting at a time: hidden size from 32 to 256, dropout from 0.1 to 0.3, and learning rate from 0.0003 to 0.01. These plots show validation AUC on top and accuracy on the bottom, and the dotted line is logistic regression. Every DKT setting stayed above that line. AUC only ranged from 0.742 to 0.750. The best was hidden size 128, dropout 0.2 and learning rate 0.001, which are also my defaults. The only setting that clearly hurt was a very high learning rate.

## Slide 11: No SAKT setting reached the logistic regression line

For SAKT I tuned embedding size, number of attention heads, dropout and learning rate. Here AUC only moved from 0.720 to 0.728, and no single setting got above the logistic regression line. The best combination was embedding size 128, 8 heads and dropout 0.3, which scored 0.729 on validation. So tuning is not what was holding SAKT back: the gap between model families was bigger than the gap between settings.

## Slide 12: Attention did not pull ahead on long histories

Now back to my hypothesis, specifically the long histories part. This chart shows test AUC by how many answers the student had already given. DKT is on top in every group. SAKT does not pull ahead on long histories. Against logistic regression it is flat or worse, and its worst gap is at 51 to 100 answers, minus 0.019. All models get worse on long histories. I did not test why, and there are only 93 students in the longest group, so the error bars are wide. So the verdict: my hypothesis was mostly not supported. SAKT did beat BKT, but DKT was best, not in between, and attention did not help more on long histories.

## Slide 13: What went wrong, and how I handled it

Challenges. First, the data was messier than I expected: skills stored as text like 2_37_70, and 18 percent of rows missing a skill, so I kept the first tag and cleaned the rest. Second, long histories. I split them into overlapping windows of 200 answers and scored each answer exactly once, with only earlier answers as context, to avoid leakage. Third, my laptop has no GPU, so I used small models and made training resumable. Fourth, a bug: BKT divided by zero on one skill, and I fixed it with a clip and wrote a test. And finally, avoiding fooling myself. I added tests proving that changing an answer never changes earlier predictions, a check that the models can memorize a tiny sample, and a shuffled-label check that scored 0.52 AUC, close to chance, which is what you want.

## Slide 14: About the model, the data and ML research

What I learned. About the model: a well-built simple baseline is hard to beat, and the LSTM won here, not attention. Other studies on this same dataset also found DKT ahead of SAKT, so my result is not out of line. About the data: how you split matters more than which model you pick, because splitting by student is what keeps the result honest, and with most answers being correct, accuracy looks better than it really is. About ML research: report confidence intervals and not just a higher number, check for leakage, and remember that a wrong hypothesis is still a result. The limitations are that this is one dataset, one random seed, a single-block SAKT, and the predictions are correlations, not proof of what a student actually knows.

## Slide 15: Where this could go next

Future work: run multiple seeds, try deeper attention models like AKT, use the question text and difficulty instead of only skill tags, calibrate the probabilities, and test on other datasets like ASSISTments 2012 or EdNet. For real-world use, an adaptive tutor could use these predictions to pick the next problem so a student is challenged but not stuck, and teachers could see who is likely to struggle on which skill. But because this affects students, it should support a teacher and never grade or label a student by itself. The fact that the model only catches 42 percent of wrong answers shows exactly why.

## Slide 16: Thank you. Questions?

To wrap up: DKT was the best model at 0.747 AUC and 72.7 percent accuracy on students it had never seen. My attention hypothesis did not hold, and tuning mattered little. I scored the test set once, with leakage checks along the way. All the code, tests and results are on GitHub at AnyaPolasani slash kt-assistments. Thank you, and I am happy to take questions.
