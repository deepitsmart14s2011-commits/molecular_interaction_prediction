
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from src.config import (
    MODEL_DIR,
    MODEL_PATH,
    VOCAB_PATH,
    FIGURES_DIR,
    METRICS_DIR
)

from src.dataset import MolecularInteractionDataset
from src.model import MolecularInteractionCNN


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

RANDOM_SEED = 42

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 5

EMBEDDING_DIM = 64
NUM_FILTERS = 64
DROPOUT = 0.3


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------
# DEVICE CONFIGURATION
# ----------------------------------------

def get_device():

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Training device:", device)

    return device


# ----------------------------------------
# LOAD VOCABULARIES
# ----------------------------------------

def load_vocabularies():

    if not VOCAB_PATH.exists():
        raise FileNotFoundError(
            "Vocabulary file not found. "
            "Run python -m src.encoding first."
        )

    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        vocab_data = json.load(file)

    drug_vocab_size = (
        max(vocab_data["drug_vocab"].values()) + 1
    )

    protein_vocab_size = (
        max(vocab_data["protein_vocab"].values()) + 1
    )

    return drug_vocab_size, protein_vocab_size


# ----------------------------------------
# LOAD TRAINING AND VALIDATION DATA
# ----------------------------------------

def load_data():

    train_dataset = MolecularInteractionDataset(
        split="train"
    )

    val_dataset = MolecularInteractionDataset(
        split="val"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nTraining records:", len(train_dataset))
    print("Validation records:", len(val_dataset))

    return train_dataset, train_loader, val_loader


# ----------------------------------------
# TRAIN ONE EPOCH
# ----------------------------------------

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    target_mean,
    target_std
):

    model.train()

    total_loss = 0.0
    total_records = 0

    for drug, protein, actual in loader:

        drug = drug.to(device)
        protein = protein.to(device)
        actual = actual.to(device)

        # Standardize target using training statistics.
        actual_scaled = (
            actual - target_mean
        ) / target_std

        # Clear previous gradients.
        optimizer.zero_grad()

        # Forward pass.
        predicted = model(
            drug,
            protein
        )

        # Calculate loss.
        loss = criterion(
            predicted,
            actual_scaled
        )

        # Backpropagation.
        loss.backward()

        # Update model weights.
        optimizer.step()

        batch_size = len(actual)

        total_loss += loss.item() * batch_size
        total_records += batch_size

    return total_loss / total_records


# ----------------------------------------
# VALIDATION
# ----------------------------------------

def validate_model(
    model,
    loader,
    criterion,
    device,
    target_mean,
    target_std
):

    model.eval()

    total_loss = 0.0
    total_records = 0

    with torch.no_grad():

        for drug, protein, actual in loader:

            drug = drug.to(device)
            protein = protein.to(device)
            actual = actual.to(device)

            actual_scaled = (
                actual - target_mean
            ) / target_std

            predicted = model(
                drug,
                protein
            )

            loss = criterion(
                predicted,
                actual_scaled
            )

            batch_size = len(actual)

            total_loss += loss.item() * batch_size
            total_records += batch_size

    return total_loss / total_records


# ----------------------------------------
# PLOT TRAINING HISTORY
# ----------------------------------------

def plot_training_history(history):

    plt.figure(figsize=(10, 6))

    plt.plot(
        history["epoch"],
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history["epoch"],
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("MSE Loss (standardized target)")

    plt.title(
        "Molecular Interaction Model Training History"
    )

    plt.legend()

    plt.grid(True)

    output_path = (
        FIGURES_DIR / "training_loss.png"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTraining graph saved:", output_path)


# ----------------------------------------
# MAIN TRAINING FUNCTION
# ----------------------------------------

def train_model():

    print("=" * 60)
    print("MOLECULAR INTERACTION DEEP LEARNING TRAINING")
    print("=" * 60)

    set_seed(RANDOM_SEED)

    device = get_device()

    # 1. Load datasets.
    train_dataset, train_loader, val_loader = load_data()

    # 2. Calculate target statistics from training data only.
    train_targets = train_dataset.affinity[
        train_dataset.indices
    ]

    target_mean_value = float(
        np.mean(train_targets)
    )

    target_std_value = float(
        np.std(train_targets)
    )

    if not np.isfinite(target_std_value) or target_std_value < 1e-8:
        raise ValueError(
            "Training target standard deviation is invalid."
        )

    target_mean = torch.tensor(
        target_mean_value,
        dtype=torch.float32,
        device=device
    )

    target_std = torch.tensor(
        target_std_value,
        dtype=torch.float32,
        device=device
    )

    print("\nTraining target mean:", target_mean_value)
    print("Training target standard deviation:", target_std_value)

    # 3. Load vocabulary sizes.
    drug_vocab_size, protein_vocab_size = (
        load_vocabularies()
    )

    print("\nDrug vocabulary size:", drug_vocab_size)
    print("Protein vocabulary size:", protein_vocab_size)

    # 4. Create model.
    model = MolecularInteractionCNN(
        drug_vocab_size=drug_vocab_size,
        protein_vocab_size=protein_vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_filters=NUM_FILTERS,
        dropout=DROPOUT
    ).to(device)

    print("\nModel architecture:")
    print(model)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    # 5. Define loss and optimizer.
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # 6. Training history.
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    # 7. Training loop.
    for epoch in range(1, EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            target_mean,
            target_std
        )

        val_loss = validate_model(
            model,
            val_loader,
            criterion,
            device,
            target_mean,
            target_std
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        # 8. Save best validation model.
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "drug_vocab_size": drug_vocab_size,
                "protein_vocab_size": protein_vocab_size,
                "embedding_dim": EMBEDDING_DIM,
                "num_filters": NUM_FILTERS,
                "dropout": DROPOUT,
                "target_mean": target_mean_value,
                "target_std": target_std_value,
                "best_epoch": best_epoch
            }

            torch.save(
                checkpoint,
                MODEL_PATH
            )

            print("Best model checkpoint saved!")

        else:

            patience_counter += 1

        # 9. Early stopping.
        if patience_counter >= PATIENCE:

            print(
                "\nEarly stopping activated."
            )

            break

    # 10. Save training history.
    history_df = pd.DataFrame(history)

    history_path = (
        METRICS_DIR / "training_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # 11. Plot loss graph.
    plot_training_history(history)

    # 12. Save summary.
    summary = {
        "best_epoch": best_epoch,
        "best_validation_mse": best_val_loss,
        "epochs_completed": len(history["epoch"]),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss_function": "MSE",
        "target_mean": target_mean_value,
        "target_std": target_std_value
    }

    summary_path = (
        METRICS_DIR / "training_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)
    print("Best validation MSE:", best_val_loss)
    print("Saved model:", MODEL_PATH)
    print("Training history:", history_path)
    print("Training summary:", summary_path)


if __name__ == "__main__":
    train_model()
