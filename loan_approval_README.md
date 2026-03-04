# 🏦 Loan Approval Prediction

> _"Turns out banks have been doing machine learning for decades. They just called it 'gut feeling'."_

A binary classification project that predicts whether a loan application will be **Approved (Y)** or **Rejected (N)** — complete with missing value handling, feature engineering, SMOTE for class imbalance, and a Logistic Regression vs Decision Tree showdown.

Built as part of the **Elevvo Data Science & Machine Learning programme**.

---

## 📌 Project Overview

Given a set of applicant details (income, loan amount, credit history, property area, etc.), the model learns to predict loan approval outcomes. Sounds simple. It never is.

The real challenge here isn't just building a model — it's making sure it actually works on **imbalanced data**, doesn't cheat by predicting the majority class every time, and gives us metrics that actually mean something.

---

## 📂 Project Structure

```
loan-approval-prediction/
│
├── loan_data.csv                    # Dataset (4,269 applicants, 13 columns)
├── loan_approval_prediction.ipynb   # Full analysis notebook
└── README.md                        # You are here
```

---

## 📊 Dataset

**4,269 loan applications** with the following features:

| Column               | Type        | Description                    |
| -------------------- | ----------- | ------------------------------ |
| `loan_id`            | String      | Unique application ID          |
| `gender`             | Categorical | Male / Female                  |
| `married`            | Categorical | Yes / No                       |
| `dependents`         | Categorical | 0, 1, 2, 3+                    |
| `education`          | Categorical | Graduate / Not Graduate        |
| `self_employed`      | Categorical | Yes / No                       |
| `applicant_income`   | Numeric     | Monthly income (USD)           |
| `coapplicant_income` | Numeric     | Co-applicant monthly income    |
| `loan_amount`        | Numeric     | Requested loan amount          |
| `loan_amount_term`   | Numeric     | Loan term in months            |
| `credit_history`     | Binary      | 1 = Good history, 0 = Bad      |
| `property_area`      | Categorical | Urban / Semiurban / Rural      |
| `loan_status`        | Target      | **Y = Approved, N = Rejected** |

**Class distribution:** ~62.6% Approved / ~37.4% Rejected — mildly imbalanced, handled with SMOTE.

**Missing values:** Present in 7 columns (credit_history has the most at ~8%). All handled — zero rows dropped.

---

## 🔧 Tech Stack

- **Python 3.11**
- **Pandas** — data loading & manipulation
- **NumPy** — numerical operations & custom SMOTE
- **Scikit-learn** — imputation, encoding, models, metrics
- **Matplotlib** — all visualisations

---

## 🚀 What's Inside the Notebook

### 1. 📥 Load & Explore

- Shape, data types, descriptive statistics
- Class balance check and imbalance ratio

### 2. 🔍 Exploratory Data Analysis

- Class distribution bar chart
- Income and loan amount distributions (Approved vs Rejected overlay)
- Credit history vs approval rate
- Property area vs approval rate
- Missing values per column

### 3. 🩹 Missing Value Handling

| Column Type                                   | Strategy               |
| --------------------------------------------- | ---------------------- |
| Categorical (gender, married, etc.)           | Filled with **mode**   |
| Numerical (loan_amount, credit_history, etc.) | Filled with **median** |

No rows were dropped. Every data point is precious at 2am.

### 4. ⚙️ Feature Engineering

Four new features created to boost signal:

| Feature             | Formula                             | Purpose                      |
| ------------------- | ----------------------------------- | ---------------------------- |
| `income_log`        | log(applicant + coapplicant income) | Reduces right skew           |
| `loan_amount_log`   | log(loan_amount)                    | Reduces right skew           |
| `emi`               | loan_amount / loan_term             | Estimated monthly instalment |
| `loan_income_ratio` | loan_amount / total_income          | Debt-to-income proxy         |

### 5. 🔢 Encoding & Scaling

- **LabelEncoder** for all categorical columns
- **StandardScaler** applied after train/test split (fit on train only — no data leakage)
- **Stratified split** (80/20) to preserve class ratios

### 6. 🔄 SMOTE — Class Imbalance Fix _(Bonus)_

Custom SMOTE implementation (no `imblearn` dependency):

- Identifies minority class
- For each new synthetic sample: picks a random minority point, finds its k nearest neighbours, interpolates between them
- Result: perfectly balanced training set (2,140 vs 2,140)

### 7. 🤖 Model Training

Four classifiers trained in two flavours each (with and without SMOTE):

- **Logistic Regression** — the reliable workhorse
- **Decision Tree** — interpretable, depth-limited to avoid overfitting
- **Random Forest** — ensemble of trees for robustness
- **Gradient Boosting** — sequential ensemble, usually the overachiever

### 8. 📈 Evaluation

Full metrics for each model: Accuracy, Precision, Recall, F1-Score, ROC-AUC

Confusion matrices, ROC curves, and side-by-side bar charts for all models — with and without SMOTE.

### 9. 🌳 Feature Importance

Random Forest importance scores reveal which features actually matter.

### 10. ⚔️ LR vs Decision Tree _(Bonus)_

Direct comparison across precision, recall, and F1 — with and without SMOTE — in a 2×2 confusion matrix grid.

---

## 📊 Results

| Model                   | Accuracy | Precision | Recall | F1-Score  | ROC-AUC   |
| ----------------------- | -------- | --------- | ------ | --------- | --------- |
| **Logistic Regression** | 74.6%    | 0.734     | 0.933  | **0.821** | 0.758     |
| **Gradient Boosting**   | 74.5%    | 0.736     | 0.925  | 0.820     | **0.766** |
| Decision Tree           | 73.7%    | 0.733     | 0.912  | 0.813     | 0.741     |
| Random Forest           | 72.2%    | 0.731     | 0.880  | 0.799     | 0.745     |

### What SMOTE actually changed

Without SMOTE → high recall, lower precision (model says "Approved" too often)
With SMOTE → better-balanced precision and recall, stronger minority class detection

### The #1 finding

> **Credit history dominates everything.** It's the single most important feature by a wide margin. The model didn't need to be told — it figured that out on its own. Sometimes ML is just giving receipts to what common sense already knew.

---

## ▶️ How to Run

1. **Clone the repo**

   ```bash
   git clone https://github.com/Jibex-Banks/loan-approval-prediction.git
   cd loan-approval-prediction
   ```

2. **Install dependencies**

   ```bash
   pip install pandas numpy scikit-learn matplotlib
   ```

3. **Launch the notebook**

   ```bash
   jupyter notebook loan_approval_prediction.ipynb
   ```

4. Run all cells. Watch the model learn what banks have known for centuries — but this time with actual math.

---

## 🧠 Key Takeaways

- Dropping rows with missing values = information crime. Use imputers.
- Accuracy alone is a lie on imbalanced data. Always check F1 and recall.
- SMOTE doesn't improve overall accuracy — it improves **fairness** between classes.
- Logistic Regression is embarrassingly competitive. Don't sleep on the classics.
- Feature engineering (especially log transforms) matters more than you'd think.

---

## 📬 Connect

Built by **Mudathir Mudathir** — a tech student grinding through machine learning one dataset at a time.

- 🔗 [LinkedIn](https://www.linkedin.com/in/mudathir-mudathir)
- 🐙 [GitHub](https://github.com/Jibex-Banks/)

---

## 🏷️ Tags

`machine-learning` `classification` `binary-classification` `logistic-regression` `decision-tree` `random-forest` `gradient-boosting` `smote` `imbalanced-data` `feature-engineering` `loan-prediction` `data-science` `python` `scikit-learn` `elevvo`
