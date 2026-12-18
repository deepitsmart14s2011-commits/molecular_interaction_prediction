
# src/evaluate.py

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import MODEL_PATH
from src.dataset import MolecularInteractionDataset
from src.model import MolecularInteractionCNN


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

METRICS_DIR = PROJECT_DIR / "reports" / "metrics"
FIGURES_DIR = PROJECT_DIR / "reports" / "figures"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_PATH = METRICS_DIR / "test_predictions.csv"
METRICS_PATH = METRICS_DIR / "evaluation_metrics.json"


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Evaluation device:", DEVICE)


# --------------------------------------------------
# 3. LOAD TRAINED MODEL CHECKPOINT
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
    # Compatibility with older PyTorch versions
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

print("Model checkpoint loaded successfully.")

drug_vocab_size = checkpoint["drug_vocab_size"]
protein_vocab_size = checkpoint["protein_vocab_size"]

embedding_dim = checkpoint.get("embedding_dim", 64)
num_filters = checkpoint.get("num_filters", 64)
dropout = checkpoint.get("dropout", 0.3)

target_mean = float(checkpoint["target_mean"])
target_std = float(checkpoint["target_std"])


# --------------------------------------------------
# 4. RECREATE MODEL ARCHITECTURE
# --------------------------------------------------

model = MolecularInteractionCNN(
    drug_vocab_size=drug_vocab_size,
    protein_vocab_size=protein_vocab_size,
    embedding_dim=embedding_dim,
    num_filters=num_filters,
    dropout=dropout
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE)
model.eval()

print("Model architecture restored.")
print("Best training epoch:", checkpoint.get("best_epoch", "Unknown"))


# --------------------------------------------------
# 5. LOAD TEST DATASET
# --------------------------------------------------

test_dataset = MolecularInteractionDataset(
    split="test"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test records:", len(test_dataset))


# --------------------------------------------------
# 6. GENERATE PREDICTIONS
# --------------------------------------------------

actual_values = []
predicted_values = []

with torch.no_grad():

    for drugs, proteins, affinities in test_loader:

        drugs = drugs.to(DEVICE)
        proteins = proteins.to(DEVICE)

        # Model output is standardized pKd
        predictions_scaled = model(
            drugs,
            proteins
        ).reshape(-1)

        # Convert predictions back to original pKd scale
        predictions = (
            predictions_scaled.cpu().numpy() * target_std
            + target_mean
        )

        actual = affinities.cpu().numpy()

        actual_values.extend(actual.tolist())
        predicted_values.extend(predictions.tolist())


actual_values = np.array(actual_values)
predicted_values = np.array(predicted_values)

print("Predictions generated successfully.")


# --------------------------------------------------
# 7. CALCULATE EVALUATION METRICS
# --------------------------------------------------

mae = mean_absolute_error(
    actual_values,
    predicted_values
)

mse = mean_squared_error(
    actual_values,
    predicted_values
)

rmse = np.sqrt(mse)

r2 = r2_score(
    actual_values,
    predicted_values
)

metrics = {
    "test_records": int(len(actual_values)),
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2_Score": float(r2),
    "best_training_epoch": int(
        checkpoint.get("best_epoch", 0)
    ),
    "evaluation_device": str(DEVICE)
}


# --------------------------------------------------
# 8. SAVE PREDICTIONS
# --------------------------------------------------

results = pd.DataFrame({
    "actual_pKd": actual_values,
    "predicted_pKd": predicted_values
})

results["absolute_error"] = np.abs(
    results["actual_pKd"] - results["predicted_pKd"]
)

results["residual"] = (
    results["actual_pKd"] - results["predicted_pKd"]
)

results.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# --------------------------------------------------
# 9. SAVE EVALUATION METRICS
# --------------------------------------------------

with open(METRICS_PATH, "w") as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# --------------------------------------------------
# 10. ACTUAL VS PREDICTED GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    actual_values,
    predicted_values,
    alpha=0.5
)

minimum = min(
    actual_values.min(),
    predicted_values.min()
)

maximum = max(
    actual_values.max(),
    predicted_values.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual pKd")
plt.ylabel("Predicted pKd")

plt.title("Actual vs Predicted Binding Affinity")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "08_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. RESIDUAL DISTRIBUTION GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.hist(
    results["residual"],
    bins=40,
    edgecolor="black"
)

plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")

plt.title("Prediction Residual Distribution")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "09_residual_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. RESIDUAL VS PREDICTED GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    predicted_values,
    results["residual"],
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted pKd")
plt.ylabel("Residual")

plt.title("Residuals vs Predicted Binding Affinity")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "10_residual_vs_predicted.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n========== MODEL EVALUATION RESULTS ==========")

print(f"Test records : {len(actual_values)}")
print(f"MAE          : {mae:.4f}")
print(f"MSE          : {mse:.4f}")
print(f"RMSE         : {rmse:.4f}")
print(f"R2 Score     : {r2:.4f}")

print("\nFiles saved successfully:")

print("Predictions:", PREDICTIONS_PATH)
print("Metrics:", METRICS_PATH)

print("\nEvaluation graphs saved in:", FIGURES_DIR)

print("\nMODEL EVALUATION COMPLETED.")
