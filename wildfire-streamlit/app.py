import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Wildfire Intelligence System",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# GLOBAL STYLING (ENTERPRISE UI)
# =====================================================
st.markdown("""
<style>
.main { background-color: #020617; }
h1, h2, h3 { color: #f97316; }
p, li, label { color: #e5e7eb; font-size: 15px; }

.card {
    background: #020617;
    padding: 28px;
    border-radius: 18px;
    box-shadow: 0 0 24px rgba(249,115,22,0.20);
    margin-bottom: 28px;
}

.stButton > button {
    background-color: #f97316;
    color: white;
    border-radius: 10px;
    height: 3em;
    font-weight: 600;
    border: none;
}

hr { opacity: 0.15; }
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown("""
<div class="card" style="text-align:center;">
    <h1>Wildfire Intelligence System</h1>
    <p>Operational AI platform for wildfire intensity prediction and risk assessment</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# CORE CAPABILITIES
# =====================================================
st.markdown("""
<div class="card">
<h3>Core Capabilities</h3>
<ul>
    <li>Wildfire intensity forecasting</li>
    <li>Real-time operational risk classification</li>
    <li>Explainable AI for decision transparency</li>
    <li>Scenario-based risk simulation</li>
    <li>Deployment-ready prediction pipeline</li>
</ul>
</div>
""", unsafe_allow_html=True)

# =====================================================
# DATA INGESTION
# =====================================================
st.markdown("""
<div class="card">
<h3>Data Ingestion</h3>
<p>Upload validated wildfire or environmental datasets for model training.</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload wildfire dataset (CSV format)",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.session_state["df"] = df

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("Dataset Preview")
    st.dataframe(df.head())
    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# MODEL TRAINING
# =====================================================
if "df" in st.session_state:
    st.markdown("""
    <div class="card">
    <h3>Model Training</h3>
    <p>Ensemble regression model optimized for non-linear wildfire dynamics.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Train Model"):
        df = st.session_state["df"]

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        # ----------------------------
        # MODEL EVALUATION
        # ----------------------------
        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        st.session_state["model"] = model
        st.session_state["X_columns"] = X.columns
        st.session_state["metrics"] = {
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse
        }

        st.success("Model trained and operational")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R² Score", f"{r2:.2f}")
        with col2:
            st.metric("MAE", f"{mae:.2f}")
        with col3:
            st.metric("RMSE", f"{rmse:.2f}")

# =====================================================
# PREDICTION CONSOLE
# =====================================================
if "model" in st.session_state:
    st.markdown("""
    <div class="card">
    <h3>Operational Prediction Console</h3>
    <p>Input real-time or simulated environmental parameters.</p>
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state["df"]
    inputs = []
    cols = st.columns(3)

    for i, col in enumerate(st.session_state["X_columns"]):
        with cols[i % 3]:
            value = st.slider(
                label=col,
                min_value=float(df[col].min()),
                max_value=float(df[col].max()),
                value=float(df[col].mean())
            )
            inputs.append(value)

    if st.button("Assess Wildfire Risk"):
        prediction = st.session_state["model"].predict([inputs])[0]

        st.markdown('<div class="card">', unsafe_allow_html=True)

        st.metric("Predicted Intensity Index", f"{prediction:.2f}")

        low = np.percentile(df.iloc[:, -1], 33)
        high = np.percentile(df.iloc[:, -1], 66)

        if prediction < low:
            st.success("Operational Risk Level: LOW")
        elif prediction < high:
            st.warning("Operational Risk Level: MODERATE")
        else:
            st.error("Operational Risk Level: HIGH")

        st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# EXPLAINABILITY
# =====================================================
if "model" in st.session_state:
    st.markdown("""
    <div class="card">
    <h3>Model Explainability</h3>
    <p>Feature influence on wildfire behavior.</p>
    </div>
    """, unsafe_allow_html=True)

    importance_df = pd.DataFrame({
        "Feature": st.session_state["X_columns"],
        "Impact Score": st.session_state["model"].feature_importances_
    }).sort_values(by="Impact Score", ascending=False)

    st.dataframe(importance_df)

# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<hr>
<p style="text-align:center; font-size:13px; opacity:0.7;">
Wildfire Intelligence System © 2025<br>
Operational AI for Prevention • Prediction • Preparedness
</p>
""", unsafe_allow_html=True)
