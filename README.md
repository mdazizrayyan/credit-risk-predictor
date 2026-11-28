# Credit Risk Predictor

**Will this applicant default?** This project predicts that from a loan application, explains
which factors drove the answer, and serves it as an interactive demo.

🟢 **[Try the live demo →](https://huggingface.co/spaces/azizrayyan/credit-risk-predictor)**

It's trained on the [UCI German Credit dataset](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data):
1,000 applications from a German bank, 20 features each, labelled *repaid* or *defaulted*.

## The problem

The data is 70/30 imbalanced. A model that predicts "repaid" for everyone scores 70% accuracy
and catches zero bad loans — a useful reminder that accuracy is a poor guide when one class
matters more than the other.

In lending the two mistakes are not priced equally. Declining a good customer costs a margin;
approving one who defaults costs the principal. So this project optimises **recall on the default
class**, and treats accuracy as a sanity check rather than a goal.

## Results

Held-out 20% test set — 200 applications, 60 of them defaults:

| Model | Accuracy | Recall (defaults) | Precision (defaults) | ROC-AUC |
|---|---|---|---|---|
| Logistic regression, default weights | 0.775 | 0.583 | 0.636 | 0.800 |
| **Logistic regression, class-balanced** | 0.750 | **0.800** | 0.558 | 0.801 |
| Random forest, class-balanced | 0.765 | 0.617 | 0.607 | 0.799 |

The chosen model catches **48 of the 60 defaults**, at the cost of flagging 38 good applicants
for review — roughly 43% of applications. That is the trade the business problem asks for.

One honest caveat: all three models are tied on ROC-AUC, because AUC only measures how well
applicants are *ranked*, not where the 0.5 cut-off lands. What separates them is how many defaults
survive that cut-off. With 60 positives in the test set, the gap between 80% and 62% recall is 11
applications — operationally meaningful, statistically thin.

## Why the simpler model won

- **Recall.** The class-balanced logistic regression catches 18 points more of the default class
  than the random forest at the same threshold, with no tuning to do it.
- **Explainability.** A coefficient per feature, plus SHAP contributions that reduce to
  `coefficient × feature value` — the same explanation a credit committee can read and a regulator
  can audit.
- **Nothing to defend.** No depth, no leaf size, no seed sensitivity. On 800 training rows that
  matters more than a fraction of a point of AUC.

## What the model learned

SHAP on the test set says the risk drivers are the ones a loan officer would use: **larger
`credit_amount`, higher `installment_rate`, a negative checking balance, missing property, and
longer `duration`** all push risk up, while comfortable savings and long employment pull it down.
Large, long commitments against a thin monthly margin are exactly the profile that defaults.

Two results are worth flagging rather than hiding:

- **"No checking account" comes out protective**, and a "critical" credit history slightly so —
  both against intuition. Partly an encoding artefact (every category gets its own dummy, no
  reference level dropped, so coefficients are only identified relative to the average applicant
  and can flip under collinearity) and partly because these are coarse 1994 bands, not real
  balances.
- **Demographics carry small but non-zero weight.** `personal_status` and `foreign_worker`
  coefficients sit near ±0.15 against ±0.4 for the strongest economic features — small enough to
  be noise on 800 rows, large enough that fairness testing has to be explicit rather than assumed.

Both points are reasons to validate the model before it touches a real decision, which is exactly
what the "what I'd do next" section covers.

## What's in the repo

```
credit_risk_predictor.ipynb   analysis, model comparison, SHAP, artifact export (executed)
app.py                        Gradio demo with per-applicant explanations
requirements.txt              dependencies
metrics.json                  metrics from the last notebook run
data/german.data              the dataset (78 KB, committed so the notebook runs offline)
```

## Running it

```bash
pip install -r requirements.txt

jupyter lab credit_risk_predictor.ipynb   # trains the model, writes model.pkl / scaler.pkl / columns.json
python app.py                             # serves the demo on http://127.0.0.1:7860
```

The notebook writes the three artifacts the app loads, so run it first (the `.pkl` files are
git-ignored on purpose — they're build outputs, not source). The whole notebook executes in a few
seconds on a CPU.

## What I'd do next

- **Validate properly.** One 80/20 split on 1,000 rows gives wide error bars; 5-fold
  cross-validation with confidence intervals is the minimum bar for a claim like "80% recall".
- **Calibrate the probabilities.** Linear models on reweighted data are poorly calibrated, and a
  calibrated score is what you need if the number is going to be shown to a loan officer.
- **Set the threshold from the economics**, not from 0.5 — using the cost of a missed default
  against the margin on an approved loan.
- **Get recent data and monitor drift.** German Credit is from 1994; nothing here transfers to a
  modern portfolio without recalibration. Population stability index on the inputs would catch the
  `checking_account` shift that would silently degrade this model.
- **Fairness audit.** Test error rates and approval rates across `personal_status` and
  `foreign_worker` groups, and decide deliberately whether those features belong in the model.

## Notes

- This is a portfolio demo on public, 30-year-old data. It is not a lending tool, and the
  probabilities it shows should not be read as calibrated credit scores.
- Numbers above were produced with scikit-learn 1.9.1; re-running on a different release can move
  thresholded recall by a few points even when ROC-AUC holds steady.
- Built with Python, scikit-learn, SHAP and Gradio; deployed on Hugging Face Spaces.
