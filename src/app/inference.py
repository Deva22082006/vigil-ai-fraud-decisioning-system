import torch, pickle, json, os
import pandas as pd
import numpy as np
from model_def import FraudMLP

ARTIFACTS_DIR = r"C:\Users\<you>\Projects\Vigil\artifacts\base_classifier_v1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_fraud_model(artifacts_dir=ARTIFACTS_DIR):
    checkpoint = torch.load(
        os.path.join(artifacts_dir, "fraud_model_final.pt"),
        map_location=DEVICE, weights_only=False   # False required — see Session note
    )
    model = FraudMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        n_residual_blocks=checkpoint["n_residual_blocks"],
        dropout=checkpoint["dropout"],
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with open(os.path.join(artifacts_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(artifacts_dir, "label_encoders.pkl"), "rb") as f:
        encoders = pickle.load(f)
    with open(os.path.join(artifacts_dir, "metadata.json"), "r") as f:
        metadata = json.load(f)

    return model, scaler, encoders, metadata

def predict_transaction(raw_row: dict, model, scaler, encoders, metadata, return_embedding=False):
    row = pd.DataFrame([raw_row])
    for col in metadata["categorical_cols"]:
        val = str(row.at[0, col]) if col in row.columns else "missing"
        le = encoders[col]
        row.at[0, col] = val if val in le.classes_ else le.classes_[0]
        row[col] = le.transform(row[col].astype(str))
    for col in metadata["numeric_cols"]:
        if col not in row.columns:
            row[col] = 0.0

    ordered = row[metadata["feature_order"]].values.astype(np.float32)
    scaled = scaler.transform(ordered)
    x = torch.tensor(scaled, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        if return_embedding:
            logit, emb = model(x, return_embedding=True)
            prob = torch.sigmoid(logit).cpu().numpy()[0]
            return float(prob), emb.cpu().numpy()[0]
        logit = model(x)
        return float(torch.sigmoid(logit).cpu().numpy()[0])

if __name__ == "__main__":
    model, scaler, encoders, metadata = load_fraud_model()
    print(f"Loaded model | threshold={metadata['threshold']:.4f} | test PR-AUC={metadata['test_pr_auc']:.4f}")