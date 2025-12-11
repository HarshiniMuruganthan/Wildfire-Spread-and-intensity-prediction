import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

st.title("🔥 Wildfire Spread & Intensity Prediction")

st.write("Upload your wildfire dataset to train the model")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### Dataset Preview")
    st.dataframe(df)

    # Store dataset in session_state
    st.session_state['df'] = df

# -----------------------------
# Train Model
# -----------------------------
if 'df' in st.session_state:
    df = st.session_state['df']

    if st.button("Train Model"):
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor()
        model.fit(X_train, y_train)

        # Save model and test data in session_state
        st.session_state['model'] = model
        st.session_state['X_test'] = X_test
        st.session_state['y_test'] = y_test

        score = model.score(X_test, y_test)
        st.success(f"Model trained successfully! Accuracy: {score:.2f}")

# -----------------------------
# Predict Inputs
# -----------------------------
if 'model' in st.session_state:
    st.write("### Predict Wildfire Intensity")
    inputs = []
    for col in st.session_state['df'].columns[:-1]:
        value = st.number_input(f"Enter {col}", value=0.0)
        inputs.append(value)

    if st.button("Predict"):
        model = st.session_state['model']  # retrieve model from session_state
        result = model.predict([inputs])[0]
        st.write(f"🔥 **Predicted Intensity: {result:.2f}**")
