from pathlib import Path
import torch
import pickle
import json
import pandas as pd
import numpy as np

from model_def import FraudMLP


# Automatically find the Vigil project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Path to model artifacts
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "base_classifier_v1"

# CPU or GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_fraud_model(artifacts_dir=ARTIFACTS_DIR):

    # Make sure the model file exists
    checkpoint_path = artifacts_dir / "fraud_model_final.pt"

    print(f"Loading model from: {checkpoint_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model file not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = FraudMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        n_residual_blocks=checkpoint["n_residual_blocks"],
        dropout=checkpoint["dropout"],
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load scaler
    with open(artifacts_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # Load label encoders
    with open(artifacts_dir / "label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    # Load metadata
    with open(artifacts_dir / "metadata.json", "r") as f:
        metadata = json.load(f)

    return model, scaler, encoders, metadata


def predict_transaction(
    raw_row: dict,
    model,
    scaler,
    encoders,
    metadata,
    return_embedding=False
):
    row = pd.DataFrame([raw_row])

    # Process categorical columns
    for col in metadata["categorical_cols"]:
        val = str(row.at[0, col]) if col in row.columns else "missing"

        le = encoders[col]

        row.at[0, col] = (
            val if val in le.classes_
            else le.classes_[0]
        )

        row[col] = le.transform(row[col].astype(str))

    # Process numeric columns
    for col in metadata["numeric_cols"]:
        if col not in row.columns:
            row[col] = 0.0

    # Put columns in correct order
    ordered = row[
        metadata["feature_order"]
    ].values.astype(np.float32)

    # Scale features
    scaled = scaler.transform(ordered)

    # Convert to PyTorch tensor
    x = torch.tensor(
        scaled,
        dtype=torch.float32
    ).to(DEVICE)

    # Make prediction
    with torch.no_grad():

        if return_embedding:
            logit, emb = model(
                x,
                return_embedding=True
            )

            prob = torch.sigmoid(
                logit
            ).cpu().numpy()[0]

            return float(prob), emb.cpu().numpy()[0]

        logit = model(x)

        return float(
            torch.sigmoid(logit).cpu().numpy()[0]
        )


if __name__ == "__main__":

    model, scaler, encoders, metadata = load_fraud_model()

    print(
        f"Loaded model | "
        f"threshold={metadata['threshold']:.4f} | "
        f"test PR-AUC={metadata['test_pr_auc']:.4f}"
    )