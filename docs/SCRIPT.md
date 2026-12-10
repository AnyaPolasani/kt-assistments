# Presentation script, 6-minute version

Each section matches one slide; the same text is in the deck’s speaker notes.

## Slide 1: Can attention predict a student’s next answer?

Hi everyone, I’m Anya. My project is about a question tutoring apps care about: if we look at the questions a student has already answered, can we guess if they’ll get the next one right? I tried this on real data from an online math tutor, comparing simple models against more advanced ones. And a heads up: my prediction going in turned out to be wrong.

## Slide 2: Knowledge tracing: will the student get the next question right?

The problem is called knowledge tracing. After every answer a student gives, we want to say something like, “there’s a 70 percent chance they get the next one right.” An app could use that to pick problems that aren’t too easy or too hard, and a teacher could see who’s stuck. My goal was to put simple and fancy models side by side on the same data. My guess was that the fancy attention model, called SAKT, would win, especially for students who’d answered a lot of questions.

## Slide 3: ASSISTments 2009–10: real student answers from an online math tutor

The data comes from ASSISTments, a free online math tutor used in real classrooms. After cleaning, I had about 3,600 students, 109 math skills, and around 258,000 answers, and about two thirds of those were correct. I used only the main problems, and when a question had several skill labels, I kept the first. The key choice: I split by student, 70 percent to learn from, 15 to tune on, and 15 for the final test, so no student is in two groups. Otherwise a model could just remember a student. And every prediction only uses earlier answers, never the future.

## Slide 4: Supervised classification, four real models

This is a supervised classification problem. Supervised means every past answer is labeled right or wrong, and classification means we’re sorting into those two groups. Here are the models, simple to fancy. Logistic regression is a formula that adds up clues, like how many of these questions the student got right lately. BKT is an older idea that guesses, skill by skill, whether the student has “got it” yet. DKT is a neural network that reads the answers in order and keeps a running memory, like a tutor taking notes. SAKT uses attention: it looks back and focuses on the most relevant past answers. I picked my final model using the practice group, and DKT scored best there, so that’s the one I locked in before touching the final test.

## Slide 5: DKT is best: 72.7% accuracy and 0.747 AUC

Here are the final results, on 545 students the models never saw. DKT wins on every measure: 72.7 percent accuracy, and an F1 score of 0.811, which balances catching right answers against false alarms. AUC is 0.747. That means: pick one right answer and one wrong answer at random, how often does the model give the right one the higher chance? 50 percent is a coin flip. RMSE is how far off the percentages are, so lower is better. DKT beats logistic regression by only 1.4 points of AUC, but I re-ran the comparison on lots of random re-draws of students, and it held up.

## Slide 6: DKT catches 88% of correct answers but only 42% of wrong ones

This table shows how the model’s guesses compared to what really happened. DKT correctly spots 88 percent of the right answers, but only 42 percent of the wrong ones. So it’s too optimistic, which makes sense since most answers are right. But for a tutoring app, the wrong answers are the ones we most want to catch.

## Slide 7: Tuning moved validation AUC only between 0.742 and 0.750

Models have settings you pick before training, like dials. For DKT, I turned three, one at a time: how big its memory is, how much it’s stopped from over-memorizing, and how fast it learns. The score only moved between 0.742 and 0.750, and the best was just my starting settings. SAKT was the same story, between 0.720 and 0.728, and never got above the dotted logistic regression line. So tuning wasn’t the issue.

## Slide 8: Attention did not pull ahead on long histories

Now let’s check my guess. This chart splits students by how many answers they’d already given. DKT is on top in every group. SAKT doesn’t pull ahead for long histories, it’s about the same as or worse than logistic regression. So my guess was mostly wrong. SAKT beat BKT, but DKT was the winner, and attention didn’t help more on long histories.

## Slide 9: What went wrong, and how I handled it

A few challenges. The data was messy, with skills stored in a weird format and 18 percent of rows missing a skill, so I cleaned it up. Long student histories had to be cut into overlapping chunks, with every answer predicted once. I only had a laptop, so I used smaller models. One old model divided by zero, so I fixed it and added a test. And to make sure I wasn’t fooling myself, I scrambled the right answers on purpose, and the model scored about 0.52, basically a coin flip, which is what it should do.

## Slide 10: About the model, the data and ML research

What did I learn? A good simple baseline is hard to beat, and here the memory-style model won over attention, which matches other studies on this data. How you split the data matters a lot, and when most answers are correct, accuracy can look better than it is. And being wrong about your guess is still a real result. Some limits: one dataset, one random setup, and these are patterns, not proof of what a student knows.

## Slide 11: Where this could go next

Next steps: run it several times with different random starts, try bigger attention models, and use the actual question text instead of just skill labels. In the real world, an adaptive tutor could give each student problems that stretch them without stalling them, and teachers could see who’s likely to struggle on what. But it should help a teacher, not grade a student on its own, especially since it only catches 42 percent of wrong answers. All my code is on GitHub. Thank you, and I’m happy to take questions.
