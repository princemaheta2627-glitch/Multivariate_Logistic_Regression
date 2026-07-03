# Multivariate Logistic Regression — Pima Indian Diabetes Prediction

A binary classification project that predicts diabetes diagnosis using **seven clinical features** from the well-known Pima Indian Diabetes dataset, built with `scikit-learn`'s Logistic Regression.

---

## 1. Project Objective

Build a multivariate logistic regression model that predicts whether a patient has diabetes using multiple independent clinical features simultaneously, and evaluate how well those features — together — separate diabetic from non-diabetic patients.

## 2. Dataset

| Attribute | Detail |
|---|---|
| File | `pima_indian_diabetes.csv` |
| Observations | 392 patients |
| Missing values | None |
| Target variable | `Diabetes` (1 = diabetic, 0 = non-diabetic) |
| Diabetes prevalence | 33.16% (130 of 392 patients) |

**Independent variables (features):**

| Feature | Description |
|---|---|
| `No_Times_Pregnant` | Number of pregnancies |
| `Plasma_Glucose` | Plasma glucose concentration |
| `Diastolic_BP` | Diastolic blood pressure (mm Hg) |
| `Triceps` | Triceps skinfold thickness (mm) |
| `Insulin` | 2-hour serum insulin |
| `BMI` | Body mass index |
| `Age` | Age in years |

## 3. Tools & Libraries

- **Python 3**
- `pandas`, `numpy` — data handling
- `scikit-learn` — train/test split, `LogisticRegression`, evaluation metrics
- `matplotlib` — ROC curve and feature-impact visualization

## 4. Methodology

1. **Load the dataset** into a DataFrame and confirm there are no missing values.
2. **Compute baseline prevalence** — 33.16% of patients in the dataset are diabetic, which becomes the benchmark a useful model needs to beat.
3. **Feature scaling** — the seven clinical features are on very different scales (e.g. `Age` in years vs. `Insulin` in the hundreds), so each is **standardized** (z-score: subtract mean, divide by standard deviation) before modeling. This keeps the logistic regression coefficients comparable to one another.
4. **Train/test split** — 70% training / 30% testing (`random_state=100` for reproducibility), giving 274 training patients and 118 test patients.
5. **Model training** — `sklearn.linear_model.LogisticRegression` fit on the standardized features.
6. **Prediction & evaluation** — predictions generated on the held-out test set and scored with accuracy, a confusion matrix, a full classification report, and ROC-AUC.

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.7, test_size=0.3, random_state=100
)

logreg = LogisticRegression()
logreg.fit(X_train, y_train)
y_pred = logreg.predict(X_test)
```

## 5. Feature Correlation

![Correlation heatmap of the seven clinical features and the diabetes outcome](correlation_heatmap.png)

`Plasma_Glucose` shows the strongest correlation with `Diabetes` among all features, foreshadowing its dominant role in the fitted model below. `Age` and `No_Times_Pregnant` are also correlated with each other, as expected physiologically.

## 6. Model Coefficients & Interpretation

Because every feature was standardized before fitting, the coefficients below are directly comparable — they represent the change in log-odds of diabetes per **one standard deviation** change in each feature.

| Feature | Standardized Coefficient | Direction |
|---|---|---|
| Plasma_Glucose | **+1.204** | ↑ risk |
| BMI | +0.429 | ↑ risk |
| Age | +0.363 | ↑ risk |
| No_Times_Pregnant | +0.290 | ↑ risk |
| Triceps | +0.144 | ↑ risk |
| Diastolic_BP | -0.059 | ↓ risk (weak) |
| Insulin | -0.097 | ↓ risk (weak) |

*(Intercept: -0.932)*

![Bar chart showing standardized logistic regression coefficients for each feature, ranked by impact on diabetes risk](feature_coeffs.png)

- **`Plasma_Glucose` is by far the strongest predictor** — its effect on log-odds is roughly 3x larger than the next most influential feature. This aligns with clinical understanding: glucose tolerance is the most direct marker of diabetes.
- **`BMI`, `Age`, and `No_Times_Pregnant`** all show a clear, positive relationship with diabetes risk, consistent with established medical literature.
- **`Diastolic_BP` and `Insulin`** have small negative coefficients close to zero — in this model they contribute little net predictive signal once the other features are accounted for.

## 7. Model Evaluation

| Metric | Value |
|---|---|
| Train / Test split | 70% / 30% (274 / 118 patients) |
| **Accuracy** | **76.3%** |
| **ROC-AUC** | **0.714** |

**Confusion Matrix (test set, n=118)**

| | Predicted: No Diabetes | Predicted: Diabetes |
|---|---|---|
| **Actual: No Diabetes** | 68 (TN) | 12 (FP) |
| **Actual: Diabetes** | 16 (FN) | 22 (TP) |

**Classification Report**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 — No Diabetes | 0.81 | 0.85 | 0.83 | 80 |
| 1 — Diabetes | 0.65 | 0.58 | 0.61 | 38 |
| **Accuracy** | | | **0.76** | 118 |
| Macro avg | 0.73 | 0.71 | 0.72 | 118 |
| Weighted avg | 0.76 | 0.76 | 0.76 | 118 |

![ROC curve for the logistic regression model, with an AUC of 0.71](roc_curve.png)

- The model correctly identifies **85% of non-diabetic patients** (recall for class 0) but only **58% of diabetic patients** (recall for class 1) — it is noticeably better at ruling diabetes *out* than ruling it *in*.
- An ROC-AUC of 0.714 indicates the model has **fair-to-good discriminative ability**, meaningfully better than random guessing (AUC = 0.5) but well short of a highly reliable clinical screening tool.
- Given the class imbalance (33% positive), the 76.3% accuracy should be read alongside the classification report rather than in isolation — a naive model that always predicts "No Diabetes" would already score ~67.8% accuracy on this dataset.

## 8. Key Insights

- **Plasma glucose concentration is the dominant predictor of diabetes** in this dataset, consistent with its role as a direct clinical biomarker.
- **BMI, age, and pregnancy count** all independently add predictive value, supporting well-known diabetes risk factors.
- The model is **conservative in flagging positives** — recall on the diabetic class (58%) is meaningfully lower than on the non-diabetic class (85%), meaning some diabetic patients would currently be missed if this model were used for screening.
- Feature standardization was essential here: without it, coefficients would be distorted by scale differences (e.g., `Insulin` values in the hundreds vs. `BMI` in the tens), making interpretation unreliable.

## 9. Limitations & Next Steps

- **Class imbalance (33% positive)** likely contributes to the lower recall on the diabetic class; techniques like class weighting, oversampling (SMOTE), or threshold tuning could improve sensitivity.
- **Sample size (392 patients)** is moderate — a larger dataset would give more stable coefficient estimates and a more reliable test-set evaluation.
- **Linear decision boundary** — logistic regression assumes a linear relationship between the log-odds and each feature; tree-based models (Random Forest, XGBoost) could be tried to capture potential non-linear effects or feature interactions.
- **No hyperparameter tuning** was performed (default `LogisticRegression` settings); regularization strength (`C`) could be tuned via cross-validation.
- **No feature selection** step — some near-zero coefficients (`Diastolic_BP`, `Insulin`) suggest these features could potentially be dropped without hurting performance, simplifying the model.

## 10. How to Run

```bash
pip install numpy pandas scikit-learn matplotlib
jupyter notebook Multivariate_Logistic_Regression_Answer.ipynb
```

## 11. Repository Contents

| File | Description |
|---|---|
| `Multivariate_Logistic_Regression_Answer.ipynb` | Main analysis notebook |
| `pima_indian_diabetes.csv` | Source dataset |
| `correlation_heatmap.png` | Feature correlation visualization |
| `feature_coeffs.png` | Standardized coefficient / feature-impact chart |
| `roc_curve.png` | ROC curve for the fitted model |
| `README.md` | This report |

## 12. Conclusion

This project demonstrates a complete multivariate classification workflow: exploring and standardizing multiple clinical features, splitting data for honest evaluation, fitting a logistic regression model, and assessing performance with accuracy, a confusion matrix, a classification report, and ROC-AUC. The model confirms that plasma glucose, BMI, and age are the strongest drivers of diabetes risk in this population, achieving 76.3% accuracy and a 0.71 ROC-AUC — a solid baseline that highlights clear next steps (addressing class imbalance and exploring non-linear models) for improving diabetic-case recall in a real screening context.

---
**Tech stack:** Python · pandas · numpy · scikit-learn · matplotlib
