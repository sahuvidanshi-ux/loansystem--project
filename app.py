import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="🏦",
    layout="wide"
)

# Load trained models
@st.cache_resource
def load_models():
    log_model = joblib.load("log_model.pkl")
    knn_model = joblib.load("knn_model.pkl")
    nb_model = joblib.load("nb_model.pkl")

    num_imp = joblib.load("num_imp.pkl")
    cat_imp = joblib.load("cat_imp.pkl")
    ohe = joblib.load("ohe.pkl")
    scaler = joblib.load("scaler.pkl")

    return log_model, knn_model, nb_model, num_imp, cat_imp, ohe, scaler

st.title("🏦 Loan Prediction System")
st.write("Machine Learning Based Loan Approval Prediction")

try:
    models = load_models()
    st.success("All ML models loaded successfully!")

    st.subheader("Select Machine Learning Model")

    selected_model = st.selectbox(
        "Choose Model",
        [
            "Logistic Regression",
            "K-Nearest Neighbors",
            "Gaussian Naive Bayes"
        ]
    )

    st.info("Model selection successful. Input preprocessing and prediction interface will be connected next.")

except Exception as e:
    st.error(f"Model loading error: {e}")