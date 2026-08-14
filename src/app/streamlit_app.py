import streamlit as st
from inference import load_fraud_model, predict_transaction

st.title("Vigil — Base Classifier Test")

@st.cache_resource
def get_model():
    return load_fraud_model()

model, scaler, encoders, metadata = get_model()
st.write(f"Threshold: {metadata['threshold']:.4f} | Test PR-AUC: {metadata['test_pr_auc']:.4f}")

st.subheader("Enter a transaction (minimal example — expand fields as needed)")
amt = st.number_input("TransactionAmt", value=100.0)

if st.button("Predict"):
    raw_row = {"TransactionAmt": amt}  # extend with real feature columns
    prob = predict_transaction(raw_row, model, scaler, encoders, metadata)
    st.metric("Fraud probability", f"{prob:.4f}")
    st.write("FRAUD" if prob >= metadata["threshold"] else "Legit")