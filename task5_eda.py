"""
Task 5: Exploratory Data Analysis (EDA) script for the Titanic dataset.

This module downloads the dataset (if not already available), performs feature
engineering, generates exploratory visualizations, and exports a PDF report of
the findings together with intermediate CSV artifacts.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"


def load_titanic_data(force_download: bool = False) -> pd.DataFrame:
    """Download (if needed) and load the Titanic dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "titanic.csv"

    if force_download or not csv_path.exists():
        df = pd.read_csv(DATA_URL)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add helper features used in downstream analysis."""
    engineered = df.copy()
    engineered["FamilySize"] = engineered["SibSp"] + engineered["Parch"] + 1
    engineered["IsAlone"] = (engineered["FamilySize"] == 1).astype(int)
    engineered["Deck"] = engineered["Cabin"].str[0]
    engineered["Title"] = engineered["Name"].str.extract(r",\\s([^\\.]+)\\.")

    return engineered


def save_summary_tables(df: pd.DataFrame) -> None:
    """Persist descriptive statistics and data dictionary style tables."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(
        {
            "dtype": df.dtypes,
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(),
        }
    )
    summary.to_csv(OUTPUT_DIR / "column_summary.csv")

    numeric_desc = df.select_dtypes("number").describe().T
    numeric_desc.to_csv(OUTPUT_DIR / "numeric_description.csv")

    categorical_cols = df.select_dtypes("object").columns
    categorical_desc = df[categorical_cols].describe().T
    categorical_desc.to_csv(OUTPUT_DIR / "categorical_description.csv")


def _final_summary_text(df: pd.DataFrame) -> str:
    surv_rate = df["Survived"].mean() * 100
    female_surv = df.groupby("Sex")["Survived"].mean().loc["female"] * 100
    male_surv = df.groupby("Sex")["Survived"].mean().loc["male"] * 100
    class_surv = (
        df.groupby("Pclass")["Survived"].mean().rename(lambda x: f"Class {x}")
    )
    family_effect = (
        df.groupby("IsAlone")["Survived"].mean().rename({0: "Family", 1: "Solo"})
    )

    class_lines = ", ".join(f"{idx}: {val:.1f}%" for idx, val in class_surv.items())
    family_lines = ", ".join(f"{idx}: {val:.1f}%" for idx, val in family_effect.items())

    return dedent(
        f"""
        • Overall survival rate: {surv_rate:.1f}%.
        • Survival gap by gender: female {female_surv:.1f}% vs male {male_surv:.1f}%.
        • Socio-economic signal: {class_lines}.
        • Traveling status: {family_lines}.
        • Fares and age exhibit right-skew with high-variance tails, suggesting
          the presence of affluent older passengers together with many young,
          low-fare travelers.
        • Heatmaps confirm that gender and class jointly explain a large share of
          variance in survival outcomes; feature interactions are crucial for any
          predictive modeling.
        """
    ).strip()


def _plot_hist(df: pd.DataFrame, column: str, bins: int = 30) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x=column, hue="Survived", bins=bins, kde=True, ax=ax)
    ax.set_title(f"{column} distribution by survival")
    return fig


def _plot_box(df: pd.DataFrame, column: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="Survived", y=column, ax=ax)
    ax.set_title(f"{column} vs Survival")
    ax.set_xlabel("Survived")
    return fig


def _plot_count(df: pd.DataFrame, column: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x=column, hue="Survived", ax=ax)
    ax.set_title(f"{column} distribution by survival")
    return fig


def _plot_heatmap(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = df[["Survived", "Pclass", "Age", "Fare", "FamilySize", "IsAlone"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation heatmap")
    return fig


def _plot_pairplot(df: pd.DataFrame) -> plt.Figure:
    pairplot = sns.pairplot(
        df[["Survived", "Age", "Fare", "FamilySize"]],
        hue="Survived",
        diag_kind="hist",
    )
    pairplot.fig.suptitle("Pairplot of numeric features", y=1.02)
    return pairplot.fig


def _summary_page(summary_text: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.27, 11.69))  # A4
    ax.axis("off")
    wrapped = "\\n".join(summary_text.splitlines())
    ax.text(
        0.02,
        0.98,
        "Task 5 – Titanic EDA Summary",
        fontsize=16,
        weight="bold",
        va="top",
    )
    ax.text(0.02, 0.9, wrapped, fontsize=12, va="top")
    return fig


def generate_report(df: pd.DataFrame) -> Path:
    figures = [
        ("age_distribution", _plot_hist(df, "Age")),
        ("fare_distribution", _plot_hist(df, "Fare")),
        ("fare_boxplot", _plot_box(df, "Fare")),
        ("sex_counts", _plot_count(df, "Sex")),
        ("pclass_counts", _plot_count(df, "Pclass")),
        ("correlation_heatmap", _plot_heatmap(df)),
        ("pairplot", _plot_pairplot(df)),
        ("summary_page", _summary_page(_final_summary_text(df))),
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT_DIR / "task5_titanic_report.pdf"

    with PdfPages(pdf_path) as pdf:
        for name, fig in figures:
            pdf.savefig(fig, bbox_inches="tight")
            fig_path = FIGURES_DIR / f"{name}.png"
            fig.savefig(fig_path, dpi=300, bbox_inches="tight")
            plt.close(fig)

    return pdf_path


def main() -> None:
    sns.set_theme(style="whitegrid")

    df = load_titanic_data()
    df = engineer_features(df)
    save_summary_tables(df)
    pdf_path = generate_report(df)
    print(f"EDA artifacts written to {OUTPUT_DIR.resolve()}")
    print(f"PDF report located at {pdf_path.resolve()}")


if __name__ == "__main__":
    main()

