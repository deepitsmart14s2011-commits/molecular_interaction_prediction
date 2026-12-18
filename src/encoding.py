
import json
import numpy as np
import pandas as pd

from src.config import (
    CLEAN_DATA_PATH,
    MODEL_DIR,
    VOCAB_PATH,
    PROCESSED_DIR
)


# Special vocabulary IDs
PAD_ID = 0
UNK_ID = 1


def build_vocabulary(sequences):
    """
    Build a character-level vocabulary.

    0 = Padding
    1 = Unknown character
    2 onwards = Actual characters
    """

    characters = sorted(
        set(
            char
            for sequence in sequences
            for char in sequence
        )
    )

    vocabulary = {
        "<PAD>": PAD_ID,
        "<UNK>": UNK_ID
    }

    for index, character in enumerate(
        characters,
        start=2
    ):
        vocabulary[character] = index

    return vocabulary


def encode_sequence(sequence, vocabulary, max_length):
    """
    Convert a text sequence into a fixed-length
    integer array.
    """

    encoded = [
        vocabulary.get(char, UNK_ID)
        for char in sequence
    ]

    # Truncate sequences longer than max_length
    encoded = encoded[:max_length]

    # Pad shorter sequences with PAD_ID
    if len(encoded) < max_length:
        encoded.extend(
            [PAD_ID] * (max_length - len(encoded))
        )

    return np.array(encoded, dtype=np.int64)


def choose_max_length(lengths, percentile=95, minimum=32):
    """
    Select a sequence length based on a percentile
    instead of automatically using the longest sequence.
    """

    length = int(
        np.ceil(
            np.percentile(lengths, percentile)
        )
    )

    return max(length, minimum)


def encode_dataset():

    print("=" * 60)
    print("MOLECULAR SEQUENCE ENCODING")
    print("=" * 60)

    # 1. Load cleaned dataset
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            "Clean dataset not found. "
            "Run preprocessing first."
        )

    df = pd.read_csv(CLEAN_DATA_PATH)

    print("\nDataset shape:", df.shape)

    # 2. Build vocabularies
    print("\nBuilding drug vocabulary...")

    drug_vocab = build_vocabulary(
        df["Drug"].astype(str)
    )

    print("Drug vocabulary size:", len(drug_vocab))

    print("\nBuilding protein vocabulary...")

    protein_vocab = build_vocabulary(
        df["Target"].astype(str)
    )

    print(
        "Protein vocabulary size:",
        len(protein_vocab)
    )

    # 3. Select maximum sequence lengths
    drug_max_length = choose_max_length(
        df["Drug"].str.len(),
        percentile=99,
        minimum=32
    )

    protein_max_length = choose_max_length(
        df["Target"].str.len(),
        percentile=95,
        minimum=100
    )

    print("\nMaximum drug sequence length:", drug_max_length)

    print(
        "Maximum protein sequence length:",
        protein_max_length
    )

    # 4. Encode drug sequences
    print("\nEncoding drug sequences...")

    drug_encoded = np.stack([
        encode_sequence(
            sequence,
            drug_vocab,
            drug_max_length
        )
        for sequence in df["Drug"].astype(str)
    ])

    # 5. Encode protein sequences
    print("\nEncoding protein sequences...")

    protein_encoded = np.stack([
        encode_sequence(
            sequence,
            protein_vocab,
            protein_max_length
        )
        for sequence in df["Target"].astype(str)
    ])

    # 6. Extract numerical target
    affinity_values = df["Y"].to_numpy(
        dtype=np.float32
    )

    # 7. Save encoded arrays
    output_path = (
        PROCESSED_DIR / "encoded_davis.npz"
    )

    np.savez_compressed(
        output_path,
        drugs=drug_encoded,
        proteins=protein_encoded,
        affinity=affinity_values
    )

    # 8. Save vocabulary and encoding settings
    vocabulary_data = {
        "drug_vocab": drug_vocab,
        "protein_vocab": protein_vocab,
        "drug_max_length": drug_max_length,
        "protein_max_length": protein_max_length,
        "padding_id": PAD_ID,
        "unknown_id": UNK_ID
    }

    with open(
        VOCAB_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            vocabulary_data,
            file,
            indent=4
        )

    # 9. Display summary
    print("\n" + "=" * 60)
    print("ENCODING SUMMARY")
    print("=" * 60)

    print("Total records:", len(df))

    print("Drug tensor shape:", drug_encoded.shape)

    print(
        "Protein tensor shape:",
        protein_encoded.shape
    )

    print(
        "Affinity target shape:",
        affinity_values.shape
    )

    print("Encoded data saved:", output_path)

    print("Vocabulary saved:", VOCAB_PATH)

    print("\nENCODING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    encode_dataset()
