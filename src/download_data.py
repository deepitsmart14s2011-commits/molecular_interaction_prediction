
import pandas as pd
from tdc.multi_pred import DTI

from src.config import RAW_DATA_PATH


def download_davis_dataset():

    print("Loading DAVIS dataset...")

    # Download DAVIS drug-target interaction dataset
    data = DTI(name="DAVIS")

    # Convert binding affinity to logarithmic scale
    data.convert_to_log(form="binding")

    # Retrieve dataset as DataFrame
    df = data.get_data(format="df")

    print("\nOriginal dataset shape:")
    print(df.shape)

    print("\nAvailable columns:")
    print(df.columns.tolist())

    print("\nFirst five records:")
    print(df.head())

    # Confirm required columns
    required_columns = [
        "Drug",
        "Target",
        "Y"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Save raw dataset
    df.to_csv(RAW_DATA_PATH, index=False)

    print("\nDataset downloaded successfully!")
    print("Saved at:", RAW_DATA_PATH)
    print("Total interaction records:", len(df))


if __name__ == "__main__":
    download_davis_dataset()
