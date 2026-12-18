
# src/predict.py

import json
from pathlib import Path

import numpy as np
import torch

from src.config import MODEL_PATH
from src.model import MolecularInteractionCNN


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

VOCAB_PATH = PROJECT_DIR / "models" / "vocabulary.json"


# --------------------------------------------------
# 2. DEVICE
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 3. LOAD VOCABULARY
# --------------------------------------------------

if not VOCAB_PATH.exists():
    raise FileNotFoundError(
        f"Vocabulary file not found: {VOCAB_PATH}"
    )

with open(VOCAB_PATH, "r") as file:
    vocabulary = json.load(file)

drug_vocab = vocabulary["drug_vocab"]
protein_vocab = vocabulary["protein_vocab"]

MAX_DRUG_LENGTH = vocabulary["drug_max_length"]
MAX_PROTEIN_LENGTH = vocabulary["protein_max_length"]

PAD_ID = vocabulary["padding_id"]
UNK_ID = vocabulary["unknown_id"]


# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}"
    )

try:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
except TypeError:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )


# --------------------------------------------------
# 5. RECREATE MODEL ARCHITECTURE
# --------------------------------------------------

model = MolecularInteractionCNN(
    drug_vocab_size=checkpoint["drug_vocab_size"],
    protein_vocab_size=checkpoint["protein_vocab_size"],
    embedding_dim=checkpoint.get("embedding_dim", 64),
    num_filters=checkpoint.get("num_filters", 64),
    dropout=checkpoint.get("dropout", 0.3)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

TARGET_MEAN = float(checkpoint["target_mean"])
TARGET_STD = float(checkpoint["target_std"])


# --------------------------------------------------
# 6. DRUG SMILES ENCODING
# --------------------------------------------------

def encode_drug(smiles):

    smiles = str(smiles).strip()

    if not smiles:
        raise ValueError(
            "Drug SMILES cannot be empty."
        )

    encoded = [
        drug_vocab.get(character, UNK_ID)
        for character in smiles
    ]

    # Truncate sequences longer than training length
    encoded = encoded[:MAX_DRUG_LENGTH]

    # Pad shorter sequences
    encoded += (
        [PAD_ID] * (MAX_DRUG_LENGTH - len(encoded))
    )

    return encoded


# --------------------------------------------------
# 7. PROTEIN SEQUENCE ENCODING
# --------------------------------------------------

def encode_protein(sequence):

    sequence = "".join(
        str(sequence).upper().split()
    )

    if not sequence:
        raise ValueError(
            "Protein sequence cannot be empty."
        )

    encoded = [
        protein_vocab.get(character, UNK_ID)
        for character in sequence
    ]

    # Truncate sequences longer than training length
    encoded = encoded[:MAX_PROTEIN_LENGTH]

    # Pad shorter sequences
    encoded += (
        [PAD_ID] * (MAX_PROTEIN_LENGTH - len(encoded))
    )

    return encoded


# --------------------------------------------------
# 8. PREDICTION FUNCTION
# --------------------------------------------------

def predict_binding_affinity(smiles, protein_sequence):

    # Encode inputs
    drug_encoded = encode_drug(smiles)

    protein_encoded = encode_protein(
        protein_sequence
    )

    # Convert to PyTorch tensors
    drug_tensor = torch.tensor(
        [drug_encoded],
        dtype=torch.long
    ).to(DEVICE)

    protein_tensor = torch.tensor(
        [protein_encoded],
        dtype=torch.long
    ).to(DEVICE)

    # Model prediction
    with torch.no_grad():

        prediction_scaled = model(
            drug_tensor,
            protein_tensor
        )

        prediction_scaled = (
            prediction_scaled.reshape(-1).item()
        )

    # Convert standardized prediction to original pKd
    predicted_pkd = (
        prediction_scaled * TARGET_STD
        + TARGET_MEAN
    )

    return float(predicted_pkd)


# --------------------------------------------------
# 9. RUN A SAMPLE PREDICTION
# --------------------------------------------------

if __name__ == "__main__":

    sample_smiles = "CCO"

    sample_protein = (
        "MKWVTFISLLFLFSSAYS"
    )

    predicted_affinity = predict_binding_affinity(
        sample_smiles,
        sample_protein
    )

    print("\n========== MOLECULAR INTERACTION PREDICTION ==========")

    print("Drug SMILES:", sample_smiles)

    print("Protein sequence:", sample_protein)

    print(
        f"Predicted binding affinity (pKd): "
        f"{predicted_affinity:.4f}"
    )

    print("\nPREDICTION COMPLETED.")
