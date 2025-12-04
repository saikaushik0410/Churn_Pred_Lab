# Customer Churn – Missing Data Lab (IBM Telco)

This project analyzes customer churn using the **IBM Telco Customer Churn** dataset,
with a focus on **missing data** and **imputation strategies**.

We:
- Explore missingness patterns (including simulated missingness in demographics).
- Add missingness indicator features.
- Compare **mean / median / KNN / MICE** imputations with **leakage-aware** cross-validation.
- Show a deliberate **leaky baseline** and discuss why it’s wrong.
- Discuss **MNAR limitations** and bias.

## Dataset

Place the IBM Telco CSV here:

```bash
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
