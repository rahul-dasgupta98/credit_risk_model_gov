# Credit Risk Model — Governance Demonstration Project

## Project Overview
A logistic regression credit default prediction model built on the 
German Credit Dataset (UCI/Kaggle, 1,000 borrowers). 

This project demonstrates core model risk governance concepts including 
model development, performance validation, explainability analysis 
(SHAP), and population stability monitoring (PSI) — aligned with 
SR 11-7 and SS1/23 model risk frameworks.

---

## Dataset
- Source: German Credit Dataset (Kaggle)
- Size: 1,000 borrowers, 10 features
- Target: Credit default risk (Good/Bad)
- Class distribution: 700 Good (70%), 300 Bad (30%)
- Missing values: Saving accounts (183), Checking account (394) 
  — treated as "none" category (absence of account is informative)

---

## Model

*Algorithm:* Logistic Regression  
*Train/Test Split:* 80/20 (stratified)  
*Preprocessing:* StandardScaler, one-hot encoding of categoricals  

---

## Validation Results

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| AUC | 0.7574 | > 0.70 | ✅ Pass |
| Gini | 0.5148 | > 0.40 | ✅ Pass |
| KS Statistic | 0.4714 | > 0.30 | ✅ Pass |
| PSI | 0.0662 | < 0.10 | ✅ Pass |

---

## Explainability (SHAP)

SHAP (SHapley Additive exPlanations) analysis confirms the model's 
decisions are driven by economically sensible features:

- Saving account richness is the strongest protective factor 
  (reduces default probability)
- Duration is the strongest risk-increasing factor 
  (longer loans = higher risk)
- Home ownership reduces risk significantly
- Age has a modest protective effect (older = lower risk)

These relationships are directionally consistent with established 
credit risk theory, supporting conceptual soundness under SS1/23 
Principle 4.

*Individual Decision Explanation (Borrower 0):*
Predicted default probability: 13.11% | Actual outcome: No Default  
Primary protective factors: Rich savings account, home ownership  
Model correctly identified this borrower as low risk.

---

## Monitoring

PSI calculated comparing training score distribution to test 
score distribution.  
PSI: [0.0662] — [✅ Pass]



---

## Governance Framework Alignment

| Requirement | Framework | Implementation |
|-------------|-----------|----------------|
| Model documentation | SR 11-7 | README |
| Performance validation | SS1/23 Principle 4 | AUC/KS/Gini metrics |
| Explainability | SS1/23 Principle 4, EU AI Act Art.13 | SHAP analysis |
| Population monitoring | SS1/23 Principle 6 | PSI calculation |
| Reproducibility | SS1/23 Principle 3 | venv + random_state=42 |

---

## Limitations

1. Small dataset (1,000 rows) — insufficient for production deployment
2. No out-of-time validation — training and test data from same period
3. Limited features — no bureau data, employment history, or 
   behavioural data available
4. Class imbalance not addressed — 70/30 split may affect threshold 
   calibration
5. Geographic scope — German dataset; relationships may not 
   generalise to other markets

---

## Files
- notes/explore_data1.ipynb — data exploration and model
- reports/roc_curve.png — ROC curve chart
- reports/score_distribution.png — score distribution by risk class
- reports/shap_summary.png — SHAP feature importance
- reports/shap_force_plot.png — individual decision explanation
- data/ — raw dataset)

---

## Environment
Python 3.12 | scikit-learn | pandas | shap | matplotlib | seaborn | numpy |