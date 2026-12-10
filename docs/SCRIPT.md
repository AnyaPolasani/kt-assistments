# Presentation script (Dec 9), plain spoken version

Each section matches one slide; the same text is in the deck’s speaker notes.

## Slide 1: Can attention predict a student’s next answer?

Hi everyone, I’m Anya. My project is about a question that tutoring apps and teachers care about: if we look at the questions a student has already answered, can we guess whether they’ll get the next one right? I tried this on real data from an online math tutor, and I compared a few different kinds of models, from really simple ones to more advanced ones. I’ll go through the idea, the models, the results, and what I learned. And a heads up: my prediction going in turned out to be wrong, which I think makes it more interesting.

## Slide 2: Knowledge tracing: will the student get the next question right?

So the problem is called knowledge tracing. Picture a student practicing math problems online. After every answer, we want to say something like, “there’s a 70 percent chance they get the next one right.” Why does that matter? Because an app could use it to pick the next problem that’s not too easy and not too hard, and a teacher could see who’s stuck on what. My goal was simple: put simple models and fancy models side by side, on the exact same data, and see if the fancy ones are actually better.

## Slide 3: ASSISTments 2009–10: real student answers from an online math tutor

The data is from ASSISTments, which is a free online math tutor used in real classrooms. After cleaning it up, I had about 3,600 students, 109 different math skills, and around 258,000 answers. About two thirds of those answers were correct. A few choices I made: I only used the main problems, not the little hint questions, since those work differently. When a question had more than one skill label, I just used the first one. And the big one: I split the students into groups, 70 percent for learning, 15 percent for tuning, and 15 percent for the final test, and no student shows up in two groups. If they did, the model could just remember a student, and the results would look better than they really are. Also, every prediction only uses answers from before, never the future.

## Slide 4: Attention-based knowledge tracing (SAKT) will outperform logistic regression and BKT at predicting next-answer correctness, especially on students with longer histories. DKT will land in between.

Before I ran anything, I wrote down my guess. I said the attention model, called SAKT, would do better than the simpler ones, especially for students who’d answered a lot of questions, and that the other deep learning model, called DKT, would land in the middle. My thinking was that attention can look back and pick out the few past questions that matter most, while the other models have to squeeze the whole history into a summary. I’ll explain what those models actually do in a minute. Just remember this guess, because we’ll check it at the end.

## Slide 5: Supervised binary classification

Quick question: what type of machine learning is this? It’s supervised classification. Supervised just means the data comes with the right answers, so every past answer is labeled correct or wrong, and the model learns from those. Classification means we’re sorting into categories, right or wrong, instead of predicting a number. The models give a percent chance, and if it’s over 50 percent we call it “correct.” That’s also why I didn’t use R squared, since that’s for predicting numbers. One thing to watch: about 66 percent of answers are correct, so a model that just always says “correct” already gets 66 percent. That’s why I look at more than just accuracy.

## Slide 6: Four real models, plus two sanity floors

Here are the models, from simple to fancy. At the bottom are two silly baselines: always say “correct,” or just use each skill’s average. Then four real ones. Logistic regression is basically a formula that adds up clues, like how many of these questions the student got right recently, and turns that into a percent. It’s fast and easy to explain, but it only sees the clues I give it. BKT is an older classic idea: for each skill, guess whether the student has “got it” yet, allowing for lucky guesses and silly mistakes. It’s easy to understand, but it treats each skill separately. DKT is a neural network that reads the answers in order and keeps a running memory, kind of like a tutor taking notes. It’s powerful, but hard to see inside. SAKT uses attention: for each new question, it looks back through the history and focuses on the most relevant past answers.

## Slide 7: Decided on validation data, before the test set was touched

So how did I pick my final model? I used a practice round first. Remember, I kept some students aside for tuning. On that practice round, DKT scored the best at 0.750 on a score called AUC, which I’ll explain in a second. Logistic regression got 0.732, SAKT 0.729, and BKT 0.713. DKT also won on accuracy and the other measures, so I picked it before ever looking at the final test. I kept logistic regression in the story on purpose, because it’s the fair comparison: if a complicated model can’t beat a simple one, it’s not worth the extra work. And I only ran the final test one time. I even set up my code so it refuses to run it twice.

## Slide 8: DKT is best: 72.7% accuracy and 0.747 AUC

Here are the final results, on 545 students the models never saw. DKT is the best on every measure. It gets 72.7 percent accuracy. The F1 score, which balances catching right answers against false alarms, is 0.811. AUC is 0.747. AUC answers this: if I pick one right answer and one wrong answer at random, how often does the model give the right one the higher chance? 50 percent is a coin flip, 100 percent is perfect. And RMSE is how far off the percentages are, so lower is better. DKT beats logistic regression by only about 1.4 points of AUC, but I checked that by re-running the comparison on lots of random re-draws of students, and it stayed above zero, so it’s real.

## Slide 9: DKT catches 88% of correct answers but only 42% of wrong ones

This is called a confusion matrix. It’s just a table of how the model’s guesses compared to what really happened. Each row is the truth, and each column is the guess. The first model just says “correct” every time. Look at DKT: it correctly spots 88 percent of the right answers, but only 42 percent of the wrong ones. So it’s too optimistic. That makes sense, since most answers are right, and wrong answers are harder to predict. But for a tutoring app, the wrong answers are the ones we most want to catch, so that’s a real weakness.

## Slide 10: Tuning moved validation AUC only between 0.742 and 0.750

Now tuning. Models have settings you choose before training, kind of like dials. For DKT I turned three dials, one at a time: how big its memory is, how much it’s forced to not over-memorize, and how fast it learns. These graphs show how the score changed. The top row is AUC and the bottom is accuracy, and the dotted line is logistic regression. The main takeaway is that none of it changed much. The score only moved between 0.742 and 0.750, and every setting stayed above the dotted line. The best one was just my starting settings. The only thing that clearly hurt was making it learn way too fast.

## Slide 11: No SAKT setting reached the logistic regression line

I did the same thing for SAKT, with four dials: the size of its internal notes, how many things it pays attention to at once, how much it’s forced to not over-memorize, and how fast it learns. Again, the score barely moved, only between 0.720 and 0.728. And no setting ever got above the dotted logistic regression line. The best combination got 0.729. So the problem wasn’t that I picked bad settings. The difference between the types of models was bigger than the difference between settings.

## Slide 12: Attention did not pull ahead on long histories

Now let’s check my guess, especially the part about students with long histories. This chart splits students by how many answers they’d already given. DKT, the blue one, is on top in every group. SAKT does not pull ahead for long histories. It’s about the same as or worse than logistic regression, and it’s furthest behind for students with 51 to 100 answers. Everything gets a bit worse with longer histories, and I didn’t test why. Also, only 93 students are in the longest group, so those lines are a bit shaky. So my answer: my guess was mostly wrong. SAKT did beat BKT, but DKT was the winner overall, and attention didn’t help more on long histories.

## Slide 13: What went wrong, and how I handled it

A few challenges. First, the data was messy. Some skills were stored in a weird text format, and about 18 percent of rows had no skill at all, so I cleaned that up. Second, some students answered hundreds of questions, so I cut those into overlapping chunks, and made sure every answer is predicted once, using only earlier answers. Third, I only have a laptop, no special graphics card, so I used smaller models and set it up so training can pause and restart. Fourth, I hit a bug where one old model divided by zero, so I fixed it and added a test. And last, I wanted to make sure I wasn’t fooling myself. I tested that changing an answer never changes earlier predictions, and when I scrambled the right answers on purpose, the model scored about 0.52, which is basically a coin flip. That’s what it should do.

## Slide 14: About the model, the data and ML research

What did I learn? About the model: a good simple baseline is hard to beat, and here the memory-style model, DKT, won over attention. Other studies on this same dataset have found something similar, so it isn’t just me. About the data: how you split it matters a lot, and when most answers are correct, accuracy can look better than it really is. About research in general: don’t just report a higher number, check whether the gap is real, watch for ways the model could cheat, and know that being wrong about your guess is still a real result. Some limits: it’s one dataset, I ran it with one random setup, my attention model is pretty small, and these are just patterns, not proof of what a student really knows.

## Slide 15: Where this could go next

For future research, I’d run it several times with different random starts, try bigger attention models, use the actual question text and difficulty instead of just the skill labels, make the percentages more trustworthy, and test on other datasets. For the real world, an adaptive tutor could use this to give each student problems that stretch them but don’t stall them, and teachers could see who’s likely to struggle on which skill. But because it affects real students, it should help a teacher, not grade or label a student on its own. The fact that it only catches 42 percent of wrong answers shows exactly why.

## Slide 16: Thank you. Questions?

To wrap up: DKT was the best model, with 72.7 percent accuracy on students it had never seen. My guess about attention didn’t hold up, tuning the settings barely mattered, and I ran the final test only once. All the code and results are on GitHub, at AnyaPolasani slash kt-assistments. Thank you, and I’m happy to take questions.
