import streamlit as st
import joblib
import pandas as pd
from src.preprocess import preprocess_data

# Page Config
st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("Customer Churn Prediction System")

# Load Model
model = joblib.load("model.pkl")
feature_names = joblib.load("features.pkl")

# =========================
# SINGLE CUSTOMER PREDICTION
# =========================

st.sidebar.header("Customer Information")

tenure = st.sidebar.number_input("Tenure (Months)", 0, 72, 12)
monthly = st.sidebar.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total = st.sidebar.number_input("Total Charges", 0.0, 10000.0, 1000.0)
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
)

# Encoding maps
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
payment_map = {
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer": 2,
    "Credit card": 3
}

# Prepare input
input_data = dict.fromkeys(feature_names, 0)

input_data["tenure"] = tenure
input_data["MonthlyCharges"] = monthly
input_data["TotalCharges"] = total
input_data["Contract"] = contract_map[contract]
input_data["InternetService"] = internet_map[internet]
input_data["PaymentMethod"] = payment_map[payment]

input_df = pd.DataFrame([input_data])

if st.button("Predict Churn"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error("Customer likely to churn ({:.2f}%)".format(probability * 100))
    else:
        st.success("Customer likely to stay ({:.2f}%)".format((1 - probability) * 100))

# =========================
# BULK CSV PREDICTION
# =========================

st.markdown("---")
st.subheader("Bulk Customer Churn Prediction (CSV Upload)")

uploaded_file = st.file_uploader(
    "Upload a CSV file (same format as training data, without Churn column)",
    type=["csv"]
)

if uploaded_file is not None:
    bulk_df = pd.read_csv(uploaded_file)

    st.write("Uploaded Data Preview")
    st.dataframe(bulk_df.head())

    # Apply preprocessing
    bulk_df_processed = preprocess_data(bulk_df)

    # Ensure correct features
    missing_cols = set(feature_names) - set(bulk_df_processed.columns)
    for col in missing_cols:
        bulk_df_processed[col] = 0

    bulk_df_processed = bulk_df_processed[feature_names]

    # Predictions
    bulk_predictions = model.predict(bulk_df_processed)
    bulk_probabilities = model.predict_proba(bulk_df_processed)[:, 1]

    # Add results
    bulk_df["Churn_Prediction"] = bulk_predictions
    bulk_df["Churn_Probability"] = bulk_probabilities

    st.success("Bulk predictions completed")

    st.write("Prediction Results Preview")
    st.dataframe(bulk_df.head())

    # Download button
    csv_data = bulk_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Predictions as CSV",
        data=csv_data,
        file_name="churn_predictions.csv",
        mime="text/csv"
    )