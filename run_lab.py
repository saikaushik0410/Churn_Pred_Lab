"""
run_lab.py

Command-line entrypoint for the Customer Churn – Missing Data Lab.
"""

from churn_lab import LabConfig, run_full_lab


if __name__ == "__main__":
    cfg = LabConfig(
        # adjust if you rename or move the dataset
        data_path="data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        simulate_missing=True,
        simulate_missing_rate=0.3,
    )
    run_full_lab(cfg)
