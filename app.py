# app.py
# Streamlit Web App for Loan Approval Prediction (SVM only)

import streamlit as st
import joblib
import pandas as pd

# -----------------------------
# Load model and preprocessor
# -----------------------------
svm_model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🏦 Bank Loan Approval Prediction")
st.write("Enter applicant details to predict loan approval status.")

# Sidebar for user inputs
st.sidebar.header("User Input Features")

def user_input_features():
    person_age = st.sidebar.number_input('Person Age', min_value=18, max_value=100, value=25)
    person_income = st.sidebar.number_input('Person Income', min_value=0, value=50000)
    person_emp_exp = st.sidebar.number_input('Employment Experience (years)', min_value=0, max_value=50, value=5)
    loan_amnt = st.sidebar.number_input('Loan Amount', min_value=0, value=10000)
    loan_int_rate = st.sidebar.number_input('Loan Interest Rate', min_value=0.0, max_value=30.0, value=10.0, format="%.2f")
    loan_percent_income = st.sidebar.number_input('Loan Percent Income (Loan Amount / Person Income)', min_value=0.0, max_value=1.0, value=0.2, format="%.2f")
    cb_person_cred_hist_length = st.sidebar.number_input('Credit History Length (years)', min_value=0, value=5)
    credit_score = st.sidebar.number_input('Credit Score', min_value=300, max_value=850, value=700)

    person_gender = st.sidebar.selectbox('Gender', ('Female', 'Male'))
    person_education = st.sidebar.selectbox('Education', ('Graduate', 'High School', 'Bachelor', 'Master', 'Doctorate'))
    person_home_ownership = st.sidebar.selectbox('Home Ownership', ('RENT', 'OWN', 'MORTGAGE', 'OTHER'))
    loan_intent = st.sidebar.selectbox('Loan Intent', ('PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION'))
    previous_loan_defaults_on_file = st.sidebar.selectbox('Previous Loan Defaults', ('No', 'Yes'))

    # Initialize a dictionary to hold all feature values, default to 0 for dummies
    raw_data = dict.fromkeys(feature_columns, 0)

    # Populate numerical features
    raw_data['person_age'] = person_age
    raw_data['person_income'] = person_income
    raw_data['person_emp_exp'] = person_emp_exp
    raw_data['loan_amnt'] = loan_amnt
    raw_data['loan_int_rate'] = loan_int_rate
    raw_data['loan_percent_income'] = loan_percent_income
    raw_data['cb_person_cred_hist_length'] = cb_person_cred_hist_length
    raw_data['credit_score'] = credit_score

    # Populate one-hot encoded categorical features
    if person_gender == 'Male':
        raw_data['person_gender_male'] = 1

    if person_education == 'Bachelor':
        raw_data['person_education_Bachelor'] = 1
    elif person_education == 'Doctorate':
        raw_data['person_education_Doctorate'] = 1
    elif person_education == 'High School':
        raw_data['person_education_High School'] = 1
    elif person_education == 'Master':
        raw_data['person_education_Master'] = 1

    if person_home_ownership == 'OTHER':
        raw_data['person_home_ownership_OTHER'] = 1
    elif person_home_ownership == 'OWN':
        raw_data['person_home_ownership_OWN'] = 1
    elif person_home_ownership == 'RENT':
        raw_data['person_home_ownership_RENT'] = 1

    if loan_intent == 'EDUCATION':
        raw_data['loan_intent_EDUCATION'] = 1
    elif loan_intent == 'HOMEIMPROVEMENT':
        raw_data['loan_intent_HOMEIMPROVEMENT'] = 1
    elif loan_intent == 'MEDICAL':
        raw_data['loan_intent_MEDICAL'] = 1
    elif loan_intent == 'PERSONAL':
        raw_data['loan_intent_PERSONAL'] = 1
    elif loan_intent == 'VENTURE':
        raw_data['loan_intent_VENTURE'] = 1

    if previous_loan_defaults_on_file == 'Yes':
        raw_data['previous_loan_defaults_on_file_Yes'] = 1

    # Create DataFrame, ensuring column order matches feature_columns
    return pd.DataFrame([raw_data], columns=feature_columns)

# -----------------------------
# Generate input and predict
# -----------------------------
input_df = user_input_features()

# Scale features (input_df already has correct columns and order)
input_scaled = scaler.transform(input_df)

if st.button("🔍 Predict Loan Approval"):
    prediction = svm_model.predict(input_scaled)
    result = "✅ Approved" if prediction[0] == 1 else "❌ Denied"
    st.success(f"Loan Status: {result}")
