"""Generate the exploratory-data-analysis figures used in the README.

Run as a module from the project root:

    python -m src.eda

Saves churn distribution, tenure vs churn, contract vs churn, and a numeric
correlation heatmap to reports/figures/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from . import config, data

sns.set_theme(style="whitegrid")


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def main():
    df = data.load_clean()
    df["ChurnLabel"] = df[config.TARGET].map({0: "No", 1: "Yes"})

    # 1. Overall churn balance.
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x="ChurnLabel", ax=ax)
    ax.set_title("Churn distribution")
    ax.set_xlabel("Churned")
    _save(fig, "eda_churn_distribution.png")

    # 2. Tenure split by churn.
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x="tenure", hue="ChurnLabel", bins=30, multiple="stack", ax=ax)
    ax.set_title("Tenure by churn")
    _save(fig, "eda_tenure_by_churn.png")

    # 3. Contract type vs churn rate.
    fig, ax = plt.subplots(figsize=(6, 4))
    rate = df.groupby("Contract")[config.TARGET].mean().sort_values()
    sns.barplot(x=rate.index, y=rate.values, ax=ax)
    ax.set_title("Churn rate by contract type")
    ax.set_ylabel("Churn rate")
    ax.tick_params(axis="x", rotation=15)
    _save(fig, "eda_contract_vs_churn.png")

    # 4. Correlation of numeric features with churn.
    fig, ax = plt.subplots(figsize=(6, 5))
    numeric = config.NUMERIC_FEATURES + [config.TARGET]
    sns.heatmap(df[numeric].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Numeric feature correlation")
    _save(fig, "eda_correlation_heatmap.png")

    print("EDA figures done.")


if __name__ == "__main__":
    main()
