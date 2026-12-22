
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
section[data-testid="stSidebar"] {
    background-color: #111c30 !important;
}

section[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}
}
}
.kpi {
    background: #17243a;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263b59;
}
.kpi h3 {
    color: #9caec7;
    font-size: 14px;
}
.kpi h2 {
    color: #60a5fa;
}
</style>
""", unsafe_allow_html=True)

# Load trained model
@st.cache_resource
def load_model():
    data = joblib.load("final_predictive_maintenance_model.pkl")
    return data["model"], data["threshold"]

model, threshold = load_model()

# Session state
if "history" not in st.session_state:
    st.session_state.history = []

if "latest" not in st.session_state:
    st.session_state.latest = None

# Sidebar navigation
st.sidebar.title("⚙️ Predictive Maintenance")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Prediction History", "Model Information"]
)

# Dashboard
if page == "Dashboard":

    st.title("⚙️ Predictive Maintenance AI")
    st.write("Machine failure prediction using Machine Learning.")

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="kpi">
        <h3>MODEL</h3>
        <h2>Random Forest</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="kpi">
        <h3>INPUT FEATURES</h3>
        <h2>6</h2>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="kpi">
        <h3>THRESHOLD</h3>
        <h2>{threshold * 100:.0f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="kpi">
        <h3>PREDICTIONS</h3>
        <h2>{len(st.session_state.history)}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("🔧 Enter Machine Parameters")
    st.write("Enter the machine sensor values below to predict its condition.")

    col1, col2 = st.columns(2)

    with col1:
        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

        air = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=300.0
        )

        process = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=400.0,
            value=310.0
        )

    with col2:
        speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=0,
            max_value=5000,
            value=1500
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=200.0,
            value=40.0
        )

        wear = st.number_input(
            "Tool Wear (minutes)",
            min_value=0,
            max_value=500,
            value=100
        )

    st.divider()

    if st.button("🔍 Analyze Machine", type="primary"):

        input_data = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature": air,
            "Process temperature": process,
            "Rotational speed": speed,
            "Torque": torque,
            "Tool wear": wear
        }])

        probability = model.predict_proba(input_data)[0][1]

        prediction = (
            "Potential Machine Failure"
            if probability >= threshold
            else "Normal Machine"
        )

        st.session_state.latest = {
            "probability": probability,
            "prediction": prediction
        }

        st.session_state.history.append({
            "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "Machine Type": machine_type,
            "Failure Probability (%)": round(probability * 100, 2),
            "Prediction": prediction
        })

    # Display prediction
    if st.session_state.latest is not None:

        result = st.session_state.latest
        probability = result["probability"]

        st.divider()
        st.subheader("📊 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Failure Probability",
                f"{probability * 100:.2f}%"
            )

            if result["prediction"] == "Potential Machine Failure":
                st.error("⚠️ Potential Machine Failure")
            else:
                st.success("✅ Normal Machine")

            st.caption(
                "This is a model estimate, not a guarantee of machine condition."
            )

        with col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                title={"text": "Failure Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#60a5fa"},
                    "steps": [
                        {"range": [0, threshold * 100],
                         "color": "#164e63"},
                        {"range": [threshold * 100, 100],
                         "color": "#7f1d1d"}
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 3},
                        "value": threshold * 100
                    }
                }
            ))

            fig.update_layout(
                paper_bgcolor="#0b1220",
                font_color="white",
                height=300
            )

            st.plotly_chart(fig, use_container_width=True)

# Prediction History
elif page == "Prediction History":

    st.title("📋 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(history_df, use_container_width=True)

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            csv,
            "prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.latest = None
            st.rerun()

    else:
        st.info("No predictions have been made yet.")

# Model Information
elif page == "Model Information":

    st.title("ℹ️ Model Information")

    st.subheader("Machine Learning Model")
    st.write("Random Forest Classifier")

    st.subheader("Dataset")
    st.write("AI4I 2020 Predictive Maintenance Dataset")

    st.subheader("Input Features")

    st.write("""
    1. Machine Type
    2. Air Temperature
    3. Process Temperature
    4. Rotational Speed
    5. Torque
    6. Tool Wear
    """)

    st.subheader("Model Performance")

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Score": [
            "97.20%",
            "56.38%",
            "77.94%",
            "65.43%"
        ]
    })

    st.dataframe(metrics, use_container_width=True)

    st.subheader("Important Note")
    st.info(
        "This project uses a trained model and a benchmark dataset. "
        "It is not connected to live industrial sensors."
    )

    st.divider()

    st.subheader("📊 Feature Importance")

    st.write(
        "The chart below shows the relative importance "
        "of each input feature in the trained model."
    )

    st.image("feature_importance.png", use_container_width=True)

    st.divider()

    st.subheader("📊 Confusion Matrix")

    st.write(
        "The confusion matrix shows how correctly "
        "the model identifies normal and failure cases."
    )

    st.image("confusion_matrix.png", use_container_width=True)
