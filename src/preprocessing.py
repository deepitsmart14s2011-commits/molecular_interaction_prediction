
import numpy as np
import pandas as pd

from src.config import RAW_DATA_PATH, CLEAN_DATA_PATH


# Standard and commonly encountered ambiguous amino acid codes.
VALID_AMINO_ACIDS = set(
    "ACDEFGHIKLMNPQRSTVWYBXZJUO"
)


def clean_smiles(value):
    """
    Clean a SMILES string without changing
    its case-sensitive chemical notation.
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value:
        return None

    return value


def clean_protein_sequence(value):
    """
    Clean and validate a protein sequence.
    """

    if pd.isna(value):
        return None

    sequence = str(value).upper()

    # Remove whitespace and line breaks.
    sequence = "".join(sequence.split())

    if not sequence:
        return None

    # Reject sequences containing unsupported characters.
    if not set(sequence).issubset(VALID_AMINO_ACIDS):
        return None

    return sequence


def preprocess_dataset():

    print("=" * 60)
    print("MOLECULAR INTERACTION DATA PREPROCESSING")
    print("=" * 60)

    # 1. Load raw dataset
    print("\n1. Loading raw dataset...")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    original_rows = len(df)

    print("Original dataset shape:", df.shape)

    # 2. Check required columns
    print("\n2. Checking required columns...")

    required_columns = [
        "Drug",
        "Target",
        "Y"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # 3. Check missing values
    print("\n3. Missing values before cleaning:")

    print(df.isnull().sum())

    # 4. Clean drug SMILES
    print("\n4. Cleaning drug SMILES...")

    df["Drug"] = df["Drug"].apply(clean_smiles)

    # 5. Clean protein sequences
    print("\n5. Cleaning protein sequences...")

    df["Target"] = df["Target"].apply(
        clean_protein_sequence
    )

    # 6. Convert binding affinity to numeric
    print("\n6. Validating binding affinity...")

    df["Y"] = pd.to_numeric(
        df["Y"],
        errors="coerce"
    )

    # Replace infinite values with missing values.
    df["Y"] = df["Y"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # 7. Remove records with invalid required fields
    print("\n7. Removing invalid records...")

    before_removal = len(df)

    df = df.dropna(
        subset=["Drug", "Target", "Y"]
    ).copy()

    removed_invalid = before_removal - len(df)

    # 8. Add sequence length features
    print("\n8. Calculating sequence lengths...")

    df["drug_length"] = df["Drug"].str.len()

    df["protein_length"] = df["Target"].str.len()

    # 9. Remove empty or impossible lengths
    df = df[
        (df["drug_length"] > 0) &
        (df["protein_length"] > 0)
    ].copy()

    # 10. Remove exact duplicate records
    print("\n9. Removing duplicate records...")

    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=["Drug", "Target", "Y"]
    ).copy()

    removed_duplicates = (
        before_duplicates - len(df)
    )

    # 11. Reset index
    df = df.reset_index(drop=True)

    # 12. Save cleaned dataset
    df.to_csv(
        CLEAN_DATA_PATH,
        index=False
    )

    # 13. Display final summary
    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)

    print("Original records:", original_rows)

    print("Invalid records removed:", removed_invalid)

    print("Duplicate records removed:", removed_duplicates)

    print("Final records:", len(df))

    print("Final dataset shape:", df.shape)

    print("\nFinal columns:")
    print(df.columns.tolist())

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nBinding affinity statistics:")
    print(df["Y"].describe())

    print("\nCleaned dataset saved successfully!")

    print("File:", CLEAN_DATA_PATH)


if __name__ == "__main__":
    preprocess_dataset()
