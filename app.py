"""
app.py

Streamlit demo for:
Customer Churn – Missing Data Lab (IBM Telco)

Run:
    streamlit run app.py
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st

from churn_lab import (
    LabConfig,
    load_telco_data,
    simulate_missingness,
    get_missingness_summary,
    run_leakage_aware_cv_for_app,
)


st.set_page_config(
    page_title="Customer Churn – Missing Data Lab (IBM Telco)",
    layout="wide",
)

st.title("📉 Customer Churn – Missing Data Lab (IBM Telco)")

st.markdown(
    """
This app uses the **IBM Telco Customer Churn** dataset to demonstrate how
different **imputation strategies** affect churn model performance when
demographic and service fields are missing.

**What you can do here:**
- Inspect missingness patterns (including optional simulated missingness).
- Compare **Mean / Median / KNN / MICE** imputation using **leakage-aware** CV.
- Learn why data leakage and MNAR matter.

The dataset is loaded from `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
"""
)

# Sidebar: configuration
st.sidebar.header("⚙️ Settings")

simulate_missing = st.sidebar.checkbox(
    "Simulate extra missingness (for demo)", value=True
)

missing_rate = st.sidebar.slider(
    "Simulated missingness rate", min_value=0.1, max_value=0.6, value=0.3, step=0.05
)

imputer_name = st.sidebar.selectbox(
    "Imputation strategy",
    ["mean", "median", "knn", "mice"],
    format_func=lambda s: s.upper(),
)

n_splits = st.sidebar.slider(
    "CV folds",
    min_value=3,
    max_value=10,
    value=5,
    step=1,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "Imputation and modeling are done inside the cross-validation pipeline to "
    "avoid **data leakage**."
)

# Load data
cfg = LabConfig(
    simulate_missing=False,  # we handle simulation in the app
)

X_raw, y = load_telco_data(cfg)

if simulate_missing:
    cols_to_mask = [
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "InternetService",
        "OnlineSecurity",
        "TechSupport",
        "PaymentMethod",
    ]
    X = simulate_missingness(
        X_raw,
        cols=cols_to_mask,
        rate=missing_rate,
        random_state=cfg.random_state,
    )
    st.info(
        f"Simulated missingness at rate ~{missing_rate:.2f} in columns: "
        f"{', '.join(cols_to_mask)}"
    )
else:
    X = X_raw.copy()
    st.info("Using dataset with only natural missingness (no simulation).")

# Data preview
st.subheader("👀 Data Preview")
st.write(pd.concat([X.head(), y.head().rename("Churn")], axis=1))

# Missingness summary
st.subheader("🔍 Missingness Summary")
miss_df = get_missingness_summary(X)
st.dataframe(miss_df)

# Simple “mask table” preview (text instead of plot for Streamlit simplicity)
st.subheader("📊 Missingness Mask (sample)")
sample = X.sample(n=min(200, len(X)), random_state=cfg.random_state)
mask = sample.isna().astype(int)
st.dataframe(mask.head())
st.caption("1 = missing, 0 = observed (sample of rows).")

st.markdown("---")
st.subheader("🧪 Imputation Comparison (Leakage-Aware CV)")

if st.button("Run cross-validation"):
    with st.spinner("Running leakage-aware cross-validation..."):
        metrics = run_leakage_aware_cv_for_app(
            X=X,
            y=y,
            imputer_name=imputer_name,
            n_splits=n_splits,
            random_state=cfg.random_state,
        )

    st.success("Cross-validation complete!")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("ROC-AUC (mean)", f"{metrics['roc_auc_mean']:.4f}")
        st.write(f"Std: {metrics['roc_auc_std']:.4f}")
    with col2:
        st.metric("Accuracy (mean)", f"{metrics['acc_mean']:.4f}")
        st.write(f"Std: {metrics['acc_std']:.4f}")

    st.info(
        "These metrics are **leakage-aware**: imputation is fitted only on the "
        "training folds inside the pipeline, then applied to the validation folds."
    )

st.markdown("---")
st.subheader("📚 MNAR Caveat")

st.markdown(
    """
This demo assumes missingness is mostly **MCAR/MAR** (Missing Completely / At Random).
If some variables are **Missing Not At Random (MNAR)** – e.g., high-risk customers are
more likely to leave certain questions blank – then:

- Simple imputers (mean/median),
- Distance-based imputers (KNN),
- Model-based imputers (MICE)

cannot fully remove the bias, because the missingness mechanism itself carries
information about the outcome. In those cases you’d need domain knowledge,
external data, or explicit modeling of the missingness process.
"""
)
