# Case Study No. 182: Loan Approval Prediction System — Project Report

**Course:** Machine Learning Fundamentals (Semester III) | **Module:** Supervised Learning – Classification (CO5)

---

## 1. Problem Statement
A financial institution receives high volumes of loan applications and needs a preliminary screening tool to predict whether an applicant is likely to qualify for loan approval based on financial and personal details. The system supports early assessment while keeping final lending decisions under human review.

## 2. Dataset & Preprocessing
- **Dataset:** `loan_data.csv` — 1,000 applicant records (`634` Approved, `366` Rejected) sampled cleanly from `loan_approval_dataset.csv`.
- **Features Used (7):** `income_annum`, `loan_amount`, `loan_term`, `cibil_score`, `no_of_dependents`, `education`, and `self_employed`.
- **Pipeline:** A Scikit-Learn `ColumnTransformer` handles missing-value imputation (median for numeric, most frequent for categorical), `StandardScaler` for numeric features, and `OneHotEncoder` for categorical features, split 80/20 (`800` train / `200` test, stratified).

## 3. Model Comparison (Test Set, n = 200)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** *(Selected)* | **97.00%** | **97.64%** | **97.64%** | **97.64%** |
| Decision Tree Classifier | 96.50% | 98.39% | 96.06% | 97.21% |
| Logistic Regression | 90.50% | 92.19% | 92.91% | 92.55% |

### Why Random Forest Was Selected
Random Forest achieved the highest **Accuracy (97.00%)** and **F1-Score (97.64%)**, providing the best balance between Precision and Recall. Unlike a single Decision Tree (which can overfit to training splits) or Logistic Regression (which assumes a linear decision boundary), Random Forest averages 100 decision trees to capture non-linear credit thresholds reliably.

## 4. Feature Importance Insights
From the trained Random Forest model:
1. **`cibil_score` (~83.6%)** is by far the strongest driver of loan approval predictions.
2. **`loan_term` (~6.1%)**, **`loan_amount` (~4.2%)**, and **`income_annum` (~3.5%)** provide secondary financial context.
3. **`no_of_dependents` (~1.5%)**, **`education` (<0.7% combined)**, and **`self_employed` (<0.6% combined)** have minimal direct weight in this dataset.

## 5. Fairness, Bias & Limitations
- **Historical Bias:** Models trained on past loan decisions can inherit systemic biases related to education, employment type, or socioeconomic proxies.
- **Credit Score Over-Reliance:** Heavy dependence on `cibil_score` may disadvantage first-time borrowers or applicants with temporary credit disruptions.
- **Experimental Use Only:** This prototype is strictly for preliminary screening; final lending decisions must always be made by a human reviewer.

## 6. Deployment Details
The complete preprocessing + Random Forest pipeline is saved in `loan_model.joblib` via `joblib.dump()` and served through `app.py` (Streamlit), ready for one-click deployment on **Streamlit Community Cloud** using `requirements.txt`.
