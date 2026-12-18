
import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    CLEAN_DATA_PATH,
    FIGURES_DIR,
    METRICS_DIR
)


# Consistent chart formatting
sns.set_theme(
    style="whitegrid",
    context="notebook"
)


def load_clean_data():

    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run python -m src.preprocessing first."
        )

    df = pd.read_csv(CLEAN_DATA_PATH)

    required = [
        "Drug",
        "Target",
        "Y",
        "drug_length",
        "protein_length"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


def save_chart(filename):

    path = FIGURES_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Chart saved:", path)


# --------------------------------------------------
# 1. Binding Affinity Distribution
# --------------------------------------------------

def plot_affinity_distribution(df):

    print("\nGenerating affinity distribution...")

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="Y",
        bins=40,
        kde=True
    )

    plt.title(
        "Distribution of Drug-Target Binding Affinity"
    )

    plt.xlabel("Binding Affinity (pKd)")

    plt.ylabel("Number of Interactions")

    save_chart("01_affinity_distribution.png")


# --------------------------------------------------
# 2. Drug SMILES Length Distribution
# --------------------------------------------------

def plot_drug_length_distribution(df):

    print("\nGenerating drug length distribution...")

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="drug_length",
        bins=40,
        kde=True
    )

    plt.title(
        "Distribution of Drug SMILES Length"
    )

    plt.xlabel("SMILES String Length (characters)")

    plt.ylabel("Number of Drug-Target Records")

    save_chart("02_drug_length_distribution.png")


# --------------------------------------------------
# 3. Protein Sequence Length Distribution
# --------------------------------------------------

def plot_protein_length_distribution(df):

    print("\nGenerating protein length distribution...")

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="protein_length",
        bins=40,
        kde=True
    )

    plt.title(
        "Distribution of Protein Sequence Length"
    )

    plt.xlabel("Protein Sequence Length (amino acids)")

    plt.ylabel("Number of Drug-Target Records")

    save_chart("03_protein_length_distribution.png")


# --------------------------------------------------
# 4. Drug Length vs Binding Affinity
# --------------------------------------------------

def plot_drug_length_vs_affinity(df):

    print("\nGenerating drug length vs affinity...")

    # Sample only for plotting if dataset is large.
    plot_df = df.sample(
        n=min(5000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=plot_df,
        x="drug_length",
        y="Y",
        alpha=0.4,
        s=25
    )

    plt.title(
        "Drug SMILES Length vs Binding Affinity"
    )

    plt.xlabel("SMILES String Length")

    plt.ylabel("Binding Affinity (pKd)")

    save_chart("04_drug_length_vs_affinity.png")


# --------------------------------------------------
# 5. Protein Length vs Binding Affinity
# --------------------------------------------------

def plot_protein_length_vs_affinity(df):

    print("\nGenerating protein length vs affinity...")

    plot_df = df.sample(
        n=min(5000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=plot_df,
        x="protein_length",
        y="Y",
        alpha=0.4,
        s=25
    )

    plt.title(
        "Protein Sequence Length vs Binding Affinity"
    )

    plt.xlabel("Protein Sequence Length (amino acids)")

    plt.ylabel("Binding Affinity (pKd)")

    save_chart("05_protein_length_vs_affinity.png")


# --------------------------------------------------
# 6. Affinity by Protein Length Group
# --------------------------------------------------

def plot_affinity_by_protein_group(df):

    print("\nGenerating protein group analysis...")

    plot_df = df.copy()

    plot_df["protein_length_group"] = pd.cut(
        plot_df["protein_length"],
        bins=[0, 100, 300, 600, 1000, float("inf")],
        labels=[
            "0-100",
            "101-300",
            "301-600",
            "601-1000",
            "1000+"
        ]
    )

    plt.figure(figsize=(11, 6))

    sns.boxplot(
        data=plot_df,
        x="protein_length_group",
        y="Y"
    )

    plt.title(
        "Binding Affinity by Protein Length Group"
    )

    plt.xlabel("Protein Sequence Length Group")

    plt.ylabel("Binding Affinity (pKd)")

    save_chart("06_affinity_by_protein_group.png")


# --------------------------------------------------
# 7. Statistical Summary
# --------------------------------------------------

def generate_statistical_summary(df):

    print("\nGenerating statistical summary...")

    summary = {
        "total_interaction_records": int(len(df)),

        "unique_drugs": int(
            df["Drug"].nunique()
        ),

        "unique_proteins": int(
            df["Target"].nunique()
        ),

        "average_binding_affinity": float(
            df["Y"].mean()
        ),

        "median_binding_affinity": float(
            df["Y"].median()
        ),

        "minimum_binding_affinity": float(
            df["Y"].min()
        ),

        "maximum_binding_affinity": float(
            df["Y"].max()
        ),

        "average_drug_length": float(
            df["drug_length"].mean()
        ),

        "average_protein_length": float(
            df["protein_length"].mean()
        )
    }

    output_path = (
        METRICS_DIR / "eda_summary.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nDATASET STATISTICAL SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nSummary saved:", output_path)


# --------------------------------------------------
# Main EDA Function
# --------------------------------------------------

def run_eda():

    print("=" * 60)

    print("MOLECULAR INTERACTION EXPLORATORY DATA ANALYSIS")

    print("=" * 60)

    df = load_clean_data()

    print("\nDataset shape:", df.shape)

    print("\nDataset information:")

    print(df.info())

    print("\nDescriptive statistics:")

    print(
        df[
            [
                "Y",
                "drug_length",
                "protein_length"
            ]
        ].describe()
    )

    # Generate all six charts
    plot_affinity_distribution(df)

    plot_drug_length_distribution(df)

    plot_protein_length_distribution(df)

    plot_drug_length_vs_affinity(df)

    plot_protein_length_vs_affinity(df)

    plot_affinity_by_protein_group(df)

    # Generate statistical report
    generate_statistical_summary(df)

    print("\n" + "=" * 60)

    print("EDA COMPLETED SUCCESSFULLY!")

    print("=" * 60)


if __name__ == "__main__":
    run_eda()
