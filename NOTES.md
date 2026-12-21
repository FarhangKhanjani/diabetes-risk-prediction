# My learning notes

How to use this: under each topic, "My answer" is what I said in the session,
word for word. "Hint" is the feedback. "My final version" is for me to write,
in my own words, ending with "...which here means [number] patients".
Reread this file at the start of each session.

---

## 1. Lowering the threshold (0.5 -> 0.2)

**My answer:** lowering the threshold catches more false alarms but increase
the chance to detect all the disease. / if the probability of having the
disease is more than 20 percent then we label it disease.

**Hint:** it *produces* false alarms (it does not "catch" them), and it raises
the *share* of diabetic patients found, not "all" of them. Numbers (logistic
regression, test set): caught 49 of 55, missed 6, false alarms 46.

**My final version:**

---

## 2. Why choosing 0.2 on the test set makes 89% too optimistic

**My answer:** (I first answered what a low threshold does, not this.)

**Hint:** the model was never trained on the test set. But a *decision* (which
threshold) was made by looking at test results, so the test set is no longer
an unseen check. Exam analogy. 0.3 -> 0.2 moved recall 41 -> 49 patients;
some of that is luck about these 154 patients. Round 3 shows this with numbers.

**My final version:**

---

## 3. Confusion matrix and the three metrics

**My answer:** recall was true positive (how many diabetic the model caught).
Healthy patient flagged as diabetic = false positive.
Precision = of the patients we flagged, how many really have diabetes.

**Hint:** recall is a *share* (TP / all diabetic), not the TP count.
Specificity = of the healthy patients, how many we correctly cleared.
Apply it: precision 0.516 means about half of the flagged list (49 of 95)
really has diabetes, so a doctor gets roughly one false alarm per two follow-ups.

**My final version:**

---

## 4. AUC

**My answer:** recall depends on threshold but AUC doesn't. / it shows the model
doesn't work randomly; most diabetic patients had higher score.

**Hint:** "higher than whom?" Pick a random diabetic and a random *healthy*
patient; AUC = how often the diabetic one gets the higher score.
Logistic regression 0.818 -> about 82% of such pairs ranked correctly.

**My final version:**

---

## 5. Logistic regression vs Random Forest vs XGBoost

**My answer:** (asked whether they use backprop: all classic ML, not deep learning)

**Hint:** LR = weighted sum squashed to a probability (uses gradients, no layers,
so no backprop). RF = many independent trees that vote (no gradients).
XGBoost = trees built one after another, each fitted to the gradient of the
current errors.

**My final version:**

---

## 6. The cleaning-order bug (clip before impute)

**My answer:** in logistic regression it weighs up the model and basically make
the model biased for the glucose unnecessarily rather than tree which has only
one yes/no answer.

**Hint:** old order clipped first, so glucose 0 became 41.5 and was never
replaced by the median (117). Fix: zeros -> missing -> median -> clip.
LR multiplies the value by a weight, so a fake 41.5 pushes the score hard
towards "healthy". A tree only asks which side of "Glucose < 50?" it falls.
Result: LR AUC 0.830 -> 0.844 after the fix; trees barely changed.

**My final version:**

---

## 7. Why model comparison never uses the test set

**My answer:** I don't know.

**Hint:** choosing a model is a decision, like choosing a threshold. Decisions
are made with cross-validation on the 614 training patients (5 groups: train on
4, score on 1, rotate). The test set is used once, at the end, for the grade.

**My final version:**

---

## 8. Why the new 87% beats the old 89%

**My answer:** because the new recall is based on a right judgement, because the
model didn't get any help from test set, so the number is reliable and legit.

**Hint:** correct. Sharper: the model never trained on the test set before
either; what changed is that no *decision* (threshold, model choice) used it.
Add the number: 47 of 54 diabetic test patients caught, 37 false alarms.

**My final version:**

---

## 9. Why XGBoost needed threshold 0.023 (logistic regression: 0.22)

**My answer:** threshold of 0.02 is a very low number, so basically it will have
a lower precision i would guess.

**Hint:** both models flagged a similar number of training patients at their
thresholds (XGBoost 365 of 614, logistic regression 340). So a low threshold
does not by itself mean "flags everyone". It means XGBoost gives many diabetic
patients very low probabilities: its "2%" is not a real 2% risk. Its
probabilities are not calibrated. The lower precision (0.499 vs 0.535) comes
from worse ranking (AUC 0.787 vs 0.844), not from the threshold number.

**My final version:**

---

## 10. Why dropping the engineered features made the model easier to explain

**My answer:** tbh im not sure why dropping engineered features helped the model.

**Hint:** the main gain was explainability, not accuracy (CV AUC 0.844 -> 0.849,
within noise). With engineered features, glucose information sat in four columns
(Glucose, Glucose_BMI, Age_Glucose, High_Glucose). The model could split the
credit any way it liked, so some weights came out negative (Age_Glucose -0.38)
and cancelled others out. The predictions were fine, but no single weight meant
"how much glucose matters". With one glucose column, its weight (and its SHAP
value) tells the whole glucose story.

**My final version:**

---

## 11. Reading the SHAP chart: a red dot far right on the Glucose row

**My answer:** far red dots means more impact.

**Hint:** two things are missing: colour and direction. Red = this patient's
glucose is HIGH. Right of zero = it pushes the risk score UP (left = down).
So: one patient with high glucose, whose glucose raised their predicted risk a lot.

**My final version:**

---

## 12. Is precision 0.57 "bad"? (decision: keep the 85% recall target)

**My answer:** but still the precision is really low. 36 out of 64 is bad.

**Hint:** 36 and 64 are both *healthy* patients (36 false alarms, 64 correctly
cleared), so 64 of 100 is specificity (0.64). Precision is 47 of 83 flagged
(0.57). Random flagging would give 0.35. Cross-validated trade-off on the
training set: recall 85% -> precision 0.56; 75% -> 0.65 but 21 more diabetic
patients missed (of 214). No threshold gets high precision without missing many
more patients; that is the limit of these 8 measurements. I kept 85% because in
screening a missed patient costs more than a follow-up test.

**My final version:**
