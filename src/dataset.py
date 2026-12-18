
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    CLEAN_DATA_PATH,
    PROCESSED_DIR
)


SPLIT_PATH = PROCESSED_DIR / "davis_splits.npz"


def create_data_splits():

    print("Creating drug-group train/validation/test splits...")

    df = pd.read_csv(CLEAN_DATA_PATH)

    # Prefer stable drug identifiers when available.
    if "Drug_ID" in df.columns:
        groups = df["Drug_ID"].astype(str).to_numpy()
    else:
        groups = df["Drug"].astype(str).to_numpy()

    all_indices = np.arange(len(df))

    # First separate 15% test data.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=42
    )

    train_val_pos, test_pos = next(
        first_split.split(
            all_indices,
            groups=groups
        )
    )

    train_val_indices = all_indices[train_val_pos]
    test_indices = all_indices[test_pos]

    # Separate 15% validation data from the remaining 85%.
    # 0.15 / 0.85 = approximately 17.65%.
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=42
    )

    train_pos, val_pos = next(
        second_split.split(
            train_val_indices,
            groups=groups[train_val_indices]
        )
    )

    train_indices = train_val_indices[train_pos]
    val_indices = train_val_indices[val_pos]

    # Verify no drug-group overlap.
    train_groups = set(groups[train_indices])
    val_groups = set(groups[val_indices])
    test_groups = set(groups[test_indices])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    np.savez_compressed(
        SPLIT_PATH,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices
    )

    print("\nSplit summary:")
    print("Training records:", len(train_indices))
    print("Validation records:", len(val_indices))
    print("Testing records:", len(test_indices))

    print("\nUnique drug groups:")
    print("Training:", len(train_groups))
    print("Validation:", len(val_groups))
    print("Testing:", len(test_groups))

    print("\nDrug-group overlap check: PASSED")

    print("Split file saved:", SPLIT_PATH)


class MolecularInteractionDataset(Dataset):
    """
    PyTorch Dataset for drug-protein interaction records.
    """

    def __init__(self, split="train"):

        data_path = PROCESSED_DIR / "encoded_davis.npz"

        if not data_path.exists():
            raise FileNotFoundError(
                "Encoded data not found. "
                "Run python -m src.encoding first."
            )

        if not SPLIT_PATH.exists():
            raise FileNotFoundError(
                "Data splits not found. "
                "Run python -m src.dataset first."
            )

        encoded = np.load(data_path)

        self.drugs = encoded["drugs"]
        self.proteins = encoded["proteins"]
        self.affinity = encoded["affinity"]

        split_data = np.load(SPLIT_PATH)

        if split not in ["train", "val", "test"]:
            raise ValueError(
                "split must be train, val, or test"
            )

        self.indices = split_data[
            f"{split}_indices"
        ]

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        real_index = self.indices[index]

        drug = torch.tensor(
            self.drugs[real_index],
            dtype=torch.long
        )

        protein = torch.tensor(
            self.proteins[real_index],
            dtype=torch.long
        )

        affinity = torch.tensor(
            self.affinity[real_index],
            dtype=torch.float32
        )

        return drug, protein, affinity


if __name__ == "__main__":
    create_data_splits()
