import streamlit as st
import pandas as pd
import joblib

# ===============================
# Load Model and Columns
# ===============================
model = joblib.load("random_forest_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("🏦 Loan Approval Prediction System")

st.write("Enter applicant details below:")

# ===============================
# User Inputs
# ===============================
no_of_dependents = st.number_input("Number of Dependents", 0, 10, 1)
education = st.selectbox("Education", ["Not Graduate", "Graduate"])
self_employed = st.selectbox("Self Employed", ["No", "Yes"])
income_annum = st.number_input("Annual Income", 100000, 10000000, 500000)
loan_amount = st.number_input("Loan Amount", 100000, 50000000, 1000000)
loan_term = st.number_input("Loan Term (Years)", 1, 30, 10)
cibil_score = st.number_input("CIBIL Score", 300, 900, 650)

# Convert categorical to numeric
education = 1 if education == "Graduate" else 0
self_employed = 1 if self_employed == "Yes" else 0

# ===============================
# Predict Button
# ===============================
if st.button("Predict Loan Status"):

    # ---------------------------
    # Feature Engineering (SAME AS TRAINING)
    # ---------------------------
    loan_income_ratio = loan_amount / income_annum
    income_per_dependent = income_annum / (no_of_dependents + 1)

    if cibil_score < 500:
        cibil_risk = 0
    elif cibil_score < 650:
        cibil_risk = 1
    else:
        cibil_risk = 2

    loan_term_risk = loan_term * loan_income_ratio

    # ---------------------------
    # Create Input DataFrame
    # ---------------------------
    input_data = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "loan_income_ratio": loan_income_ratio,
        "income_per_dependent": income_per_dependent,
        "cibil_risk": cibil_risk,
        "loan_term_risk": loan_term_risk
    }])

    # Ensure correct column order
    input_data = input_data[feature_columns]

   
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success(f"✅ Loan Approved")
        st.write(f"Approval Probability: {round(probability[1]*100,2)}%")
    else:
        st.error(f"❌ Loan Rejected")
        st.write(f"Rejection Probability: {round(probability[0]*100,2)}%")