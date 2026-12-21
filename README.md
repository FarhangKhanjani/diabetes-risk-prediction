# Diabetes Risk Prediction

Can routine measurements flag women at risk of diabetes, so that few diabetic patients are missed?

This project predicts diabetes from 8 basic measurements (glucose, BMI, age and others) in the Pima Indians Diabetes Dataset: 768 female patients. In screening, missing a diabetic patient is worse than a false alarm, so the model is tuned for **recall** (the share of diabetic patients it catches), and the cost in false alarms is reported next to it.

## Result

The final model is **logistic regression** with a decision threshold chosen by cross-validation to catch at least 85% of diabetic patients. Evaluated once on a held-out test set of 154 patients:

| Diabetic patients caught | Missed | False alarms | Healthy patients correctly cleared |
|---|---|---|---|
| **47 of 54** | 7 | 36 | 64 of 100 |

| Recall | Precision | Specificity | AUC |
|---|---|---|---|
| 0.87 | 0.57 | 0.64 | 0.81 |

In words: the model catches 87% of diabetic patients, and a little over half of the patients it flags really have diabetes. That trade-off can suit a first screening step followed by a proper test; it is not a diagnosis.

<img src="outputs/figures/confusion_matrix_test.png" width="420" alt="Confusion matrix on the test set">

**Which measurements matter (SHAP):** glucose is by far the strongest predictor (about 1.7 times BMI), followed by BMI, then pregnancies, family history (diabetes pedigree function) and age. Blood pressure and skin thickness add almost nothing once the others are known.

<img src="outputs/figures/shap_summary.png" width="560" alt="SHAP summary plot">

## Approach

Every decision (which model, which features, which threshold) was made with 5-fold cross-validation on the 614 training patients. The test set was used only for the final evaluation.

1. **Cleaning.** Zeros that are medically impossible (e.g. glucose 0) mean "not measured". They are marked missing, filled with the training-set median, and only then are outliers clipped. All of this sits in a scikit-learn `Pipeline`, so it is fitted on training data only, including inside each cross-validation fold.
2. **Model comparison.** Logistic regression, Random Forest and XGBoost, with the same cleaning (cross-validation on the training set, threshold 0.5):

   | Model | AUC | Recall | Precision |
   |---|---|---|---|
   | **Logistic regression** | **0.849 ± 0.006** | 0.589 | 0.744 |
   | Random Forest | 0.821 ± 0.018 | 0.593 | 0.702 |
   | XGBoost | 0.773 ± 0.035 | 0.584 | 0.643 |

   On 768 patients with 8 measurements, the simplest model ranks patients best.
3. **Threshold.** Lowering the threshold below 0.5 catches more diabetic patients at the cost of more false alarms. The threshold (0.245) is the highest one that still reached 85% recall on cross-validated predictions for the training set. At that recall, logistic regression had better precision than XGBoost (0.563 vs 0.484), so it was chosen as the final model.

   <img src="outputs/figures/precision_recall_cv.png" width="480" alt="Precision-recall curves">

4. **Explanation.** SHAP values for the final model: for logistic regression, a measurement's contribution for one patient is its weight times how far the patient is from the average.

**Tested and dropped:** interaction features (glucose × BMI, age × glucose, BMI × age, and high-glucose and obesity flags). They did not improve cross-validated AUC (0.844 with, 0.849 without), and they split the glucose signal across several columns with contradictory weights, which made the model harder to explain.

## Limitations

- **Small dataset.** 768 patients; the test set has 54 diabetic patients, so one patient moves test recall by about 2 percentage points. "About 85–87% recall" is the fair summary.
- **One population.** Women of Pima Indian heritage aged 21 or older. Nothing here shows the model works for men, other populations or other clinical settings.
- **Missing values.** Insulin is missing for 49% of patients and skin thickness for 30%. Their median-filled values carry little real information.
- **No external validation.** All results come from one dataset; the model has not been tested on data from elsewhere.
- **Probabilities are not calibrated.** The threshold of 0.245 is specific to this model and data; the predicted probability should not be read as a patient's exact risk.
- **Not a clinical tool.** This is a learning project, not a validated diagnostic or screening device.

## How to run

Tested with Python 3.13.

```bash
git clone https://github.com/FarhangKhanjani/diabetes-risk-prediction
cd diabetes-risk-prediction
pip install -r requirements.txt
```

Re-run the whole analysis; it writes every result to `outputs/`:

```bash
python -m src.run_all
```

Run the tests:

```bash
python -m pytest
```

For a step-by-step explanation, open `Notebooks/walkthrough.ipynb`.

## Project structure

```
diabetes-risk-prediction/
├── Data/
│   ├── diabetes.csv            # the dataset (768 patients)
│   └── README.md
├── Notebooks/
│   └── walkthrough.ipynb       # step-by-step walkthrough with outputs
├── src/
│   ├── preprocessing.py        # loading, split, cleaning pipeline
│   ├── compare_models.py       # cross-validated model comparison
│   ├── threshold.py            # threshold choice and final test evaluation
│   ├── explain.py              # SHAP for the final model
│   └── run_all.py              # runs the three steps above
├── tests/
├── outputs/
│   ├── cv_comparison.json
│   ├── threshold_results.json
│   ├── shap_importance.json
│   └── figures/
└── requirements.txt
```

## Libraries

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, pytest.

## What comes next

This is the first project in a series focused on clinical data. The next one will use MIMIC-IV, a real anonymized hospital database, to predict ICU length of stay.
