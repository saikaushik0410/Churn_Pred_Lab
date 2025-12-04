
"""
churn_lab.py

Customer Churn – Missing Data Lab on IBM Telco Dataset
-----------------------------------------------------

- Loads IBM Telco Customer Churn data.
- Cleans and pre-processes the dataset.
- Optionally simulates additional missingness in selected columns.
- Explores missingness patterns.
- Builds leakage-aware pipelines for:
    * Mean imputation (+ indicators)
    * Median imputation (+ indicators)
    * KNN imputation
    * MICE (IterativeImputer)
- Compares models with stratified cross-validation.
- Shows a leaky baseline to illustrate data leakage.
- Provides helper functions for a Streamlit app.

Run the full lab from CLI via: `python run_lab.py`.
"""

import os
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier


# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------

@dataclass
class LabConfig:
    data_path: str = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    target_col: str = "Churn"
    id_cols: Tuple[str, ...] = ("customerID",)
    random_state: int = 42
    n_splits: int = 5
    test_size: float = 0.2
    simulate_missing: bool = True
    simulate_missing_rate: float = 0.3


# -------------------------------------------------------------------
# Data loading & cleaning
# -------------------------------------------------------------------

def load_telco_data(config: LabConfig) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load IBM Telco Customer Churn dataset, clean it, and return X, y.

    Steps:
    - Read CSV.
    - Drop ID columns.
    - Convert TotalCharges to numeric (coercing blanks to NaN).
    - Encode target 'Churn' -> 1/0.
    """
    if not os.path.exists(config.data_path):
        raise FileNotFoundError(
            f"Could not find {config.data_path}. "
            f"Place the IBM Telco CSV there or update LabConfig.data_path."
        )

    df = pd.read_csv(config.data_path)

    # Drop ID columns
    for col in config.id_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Ensure TotalCharges is numeric; in IBM dataset it's sometimes object with blanks
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    if config.target_col not in df.columns:
        raise ValueError(
            f"Target column '{config.target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    y_raw = df[config.target_col]
    X = df.drop(columns=[config.target_col])

    # Map Yes/No to 1/0 (plus some common synonyms)
    if y_raw.dtype == "object":
        y = y_raw.str.strip().str.lower()
        mapping = {"yes": 1, "no": 0, "true": 1, "false": 0, "churn": 1, "no churn": 0}
        y = y.map(lambda v: mapping.get(v, v))
        y = y.astype(int)
    else:
        y = y_raw.astype(int)

    return X, y


def simulate_missingness(
    X: pd.DataFrame,
    cols: List[str],
    rate: float = 0.3,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Simulate additional missingness in selected columns to create a richer
    missing-data lab scenario.

    This does NOT change the underlying distribution, only masks some entries.
    """
    rng = np.random.RandomState(random_state)
    X_sim = X.copy()

    for col in cols:
        if col not in X_sim.columns:
            continue
        mask = rng.rand(len(X_sim)) < rate
        X_sim.loc[mask, col] = np.nan

    return X_sim


# -------------------------------------------------------------------
# Missingness exploration
# -------------------------------------------------------------------

def explore_missingness(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and print a missingness summary; return as DataFrame.
    """
    missing_counts = X.isna().sum()
    missing_pct = X.isna().mean() * 100

    missing_df = (
        pd.DataFrame(
            {
                "missing_count": missing_counts,
                "missing_pct": missing_pct,
            }
        )
        .sort_values("missing_pct", ascending=False)
    )

    print("\n=== Missingness Overview ===")
    print(missing_df[missing_df["missing_count"] > 0])

    if missing_df["missing_count"].sum() > 0:
        plt.figure(figsize=(10, 5))
        subset = missing_df[missing_df["missing_count"] > 0]
        sns.barplot(x=subset.index, y=subset["missing_pct"])
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("% Missing")
        plt.title("Missingness by Feature")
        plt.tight_layout()
        plt.show()
    else:
        print("No missing values found in features.")

    return missing_df


# -------------------------------------------------------------------
# Preprocessing & model pipelines
# -------------------------------------------------------------------

def build_preprocessor(
    X: pd.DataFrame,
    imputer_name: str,
    add_indicators_for_simple: bool = True,
) -> ColumnTransformer:
    """
    Build a ColumnTransformer for numeric + categorical features
    with the requested imputation strategy.
    """
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Choose numeric imputer
    if imputer_name == "mean":
        num_imputer = SimpleImputer(
            strategy="mean",
            add_indicator=add_indicators_for_simple,
        )
    elif imputer_name == "median":
        num_imputer = SimpleImputer(
            strategy="median",
            add_indicator=add_indicators_for_simple,
        )
    elif imputer_name == "knn":
        num_imputer = KNNImputer(
            n_neighbors=5,
            weights="uniform",
        )
    elif imputer_name == "mice":
        num_imputer = IterativeImputer(
            random_state=42,
            max_iter=10,
            sample_posterior=False,
        )
    else:
        raise ValueError(f"Unknown imputer: {imputer_name}")

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", num_imputer),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def build_model_pipeline(
    X: pd.DataFrame,
    imputer_name: str,
    model_type: str = "gb",
) -> Pipeline:
    """
    Create full pipeline: preprocessing + classifier.
    """
    # Simple imputers can add indicators; KNN/MICE we leave without.
    add_indicators_for_simple = imputer_name in ["mean", "median"]
    preprocessor = build_preprocessor(
        X=X,
        imputer_name=imputer_name,
        add_indicators_for_simple=add_indicators_for_simple,
    )

    if model_type == "gb":
        clf = GradientBoostingClassifier(random_state=42)
    elif model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )

    return pipe


# -------------------------------------------------------------------
# Evaluation helpers (leakage-aware CV)
# -------------------------------------------------------------------

def cv_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    pipeline: Pipeline,
    config: LabConfig,
    label: str,
) -> Dict[str, float]:
    """
    Leakage-aware cross-validation: imputation + model are inside the pipeline,
    so each fold only sees its training data.
    """
    skf = StratifiedKFold(
        n_splits=config.n_splits,
        shuffle=True,
        random_state=config.random_state,
    )

    roc_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=skf,
        scoring="roc_auc",
        n_jobs=-1,
    )
    acc_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=skf,
        scoring="accuracy",
        n_jobs=-1,
    )

    print(f"\n=== {label} ===")
    print(f"ROC-AUC: {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")
    print(f"Accuracy: {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")

    return {
        "roc_auc_mean": roc_scores.mean(),
        "roc_auc_std": roc_scores.std(),
        "acc_mean": acc_scores.mean(),
        "acc_std": acc_scores.std(),
    }


def train_test_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    pipeline: Pipeline,
    config: LabConfig,
    label: str,
) -> None:
    """
    Single train-test split for a more detailed classification report.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )

    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    roc = roc_auc_score(y_test, proba)
    acc = accuracy_score(y_test, preds)

    print(f"\n=== Detailed Evaluation ({label}) ===")
    print(f"ROC-AUC: {roc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, preds))


# -------------------------------------------------------------------
# Leaky baseline (for teaching)
# -------------------------------------------------------------------

def leaky_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    config: LabConfig,
) -> None:
    """
    WRONG procedure that intentionally leaks information:

    - Impute all data once using the full dataset.
    - Then run cross-validation only on the model.

    This inflates performance because test folds influence imputation.
    """
    print("\n=== Leaky Baseline (DO NOT USE IN PRODUCTION) ===")

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_num = X[numeric_features]
    X_cat = X[categorical_features]

    num_imputer = SimpleImputer(strategy="mean")
    X_num_imp = num_imputer.fit_transform(X_num)

    cat_imputer = SimpleImputer(strategy="most_frequent")
    X_cat_imp = cat_imputer.fit_transform(X_cat)

    X_cat_imp_df = pd.DataFrame(X_cat_imp, columns=categorical_features)
    X_cat_ohe = pd.get_dummies(X_cat_imp_df, drop_first=True)

    X_imp = np.hstack([X_num_imp, X_cat_ohe.values])

    clf = GradientBoostingClassifier(random_state=config.random_state)

    skf = StratifiedKFold(
        n_splits=config.n_splits,
        shuffle=True,
        random_state=config.random_state,
    )

    roc_scores = cross_val_score(
        clf,
        X_imp,
        y,
        cv=skf,
        scoring="roc_auc",
        n_jobs=-1,
    )

    print(f"Leaky ROC-AUC: {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")
    print(
        "NOTE: This is optimistic because imputation used information from all rows, "
        "including those later used as validation."
    )


# -------------------------------------------------------------------
# High-level Lab Runner
# -------------------------------------------------------------------

def run_full_lab(config: LabConfig) -> None:
    """
    Full experiment:
    - Load IBM Telco data.
    - Optionally simulate additional missingness.
    - Explore missingness.
    - Compare imputation strategies.
    - Show leaky baseline.
    - Print MNAR note.
    """
    X, y = load_telco_data(config)

    print("\nRaw data shape:", X.shape)
    print("Churn positive rate:", y.mean())

    # Simulate additional missingness in a few demographic / service columns
    if config.simulate_missing:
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
            X,
            cols=cols_to_mask,
            rate=config.simulate_missing_rate,
            random_state=config.random_state,
        )
        print(
            f"\nSimulated additional missingness in columns: {cols_to_mask} "
            f"at rate ~{config.simulate_missing_rate:.2f}"
        )

    # EDA: Missingness
    explore_missingness(X)

    # Compare imputers with leakage-aware CV
    imputers = ["mean", "median", "knn", "mice"]
    results = {}

    for imputer_name in imputers:
        pipe = build_model_pipeline(
            X=X,
            imputer_name=imputer_name,
            model_type="gb",
        )
        label = f"{imputer_name.upper()} imputation"
        metrics = cv_evaluate(
            X=X,
            y=y,
            pipeline=pipe,
            config=config,
            label=label,
        )
        results[label] = metrics

    print("\n=== Summary of CV Results ===")
    for k, v in results.items():
        print(
            f"{k}: ROC-AUC={v['roc_auc_mean']:.4f}±{v['roc_auc_std']:.4f}, "
            f"ACC={v['acc_mean']:.4f}±{v['acc_std']:.4f}"
        )

    # Select best by ROC-AUC
    best_label = max(results, key=lambda k: results[k]["roc_auc_mean"])
    best_imputer_name = best_label.split()[0].lower()

    print(f"\nBest by ROC-AUC: {best_label}")

    best_pipeline = build_model_pipeline(
        X=X,
        imputer_name=best_imputer_name,
        model_type="gb",
    )

    train_test_evaluate(
        X=X,
        y=y,
        pipeline=best_pipeline,
        config=config,
        label=best_label,
    )

    # Show leaky baseline for comparison
    leaky_baseline(X, y, config)

    print(
        "\nMNAR Note: This lab assumes data are mostly Missing Completely at Random (MCAR) "
        "or Missing At Random (MAR). If some variables are Missing Not At Random (MNAR) – "
        "for example, high-risk customers systematically leave certain questions blank – "
        "no imputer (mean/median/KNN/MICE) can fully remove bias. You’d need domain "
        "knowledge, external data, or explicit modeling of the missingness mechanism."
    )


# -------------------------------------------------------------------
# Helper for Streamlit app
# -------------------------------------------------------------------

def get_missingness_summary(X: pd.DataFrame) -> pd.DataFrame:
    """
    Return missingness summary (no printing/plotting).
    """
    missing_counts = X.isna().sum()
    missing_pct = X.isna().mean() * 100
    return (
        pd.DataFrame(
            {
                "feature": missing_counts.index,
                "missing_count": missing_counts.values,
                "missing_pct": missing_pct.values,
            }
        )
        .sort_values("missing_pct", ascending=False)
        .reset_index(drop=True)
    )


def run_leakage_aware_cv_for_app(
    X: pd.DataFrame,
    y: pd.Series,
    imputer_name: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Small wrapper for Streamlit: leakage-aware CV metrics.
    """
    config = LabConfig(
        n_splits=n_splits,
        random_state=random_state,
    )
    pipe = build_model_pipeline(
        X=X,
        imputer_name=imputer_name,
        model_type="gb",
    )
    return cv_evaluate(
        X=X,
        y=y,
        pipeline=pipe,
        config=config,
        label=f"{imputer_name.upper()} (app)",
    )
