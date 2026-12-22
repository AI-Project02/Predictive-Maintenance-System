
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #0b1220;
    color: #f8fafc;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111c30 !important;
}

section[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

/* Main headings */
h1, h2, h3 {
    color: #f8fafc !important;
}

/* KPI cards */
.kpi {
    background: linear-gradient(135deg, #17243a, #1e3352);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #304968;
    min-height: 125px;
}

.kpi-label {
    color: #a9bad0;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 1px;
}

.kpi-value {
    color: #60a5fa;
    font-size: 27px;
    font-weight: 700;
    margin-top: 12px;
}

/* Section cards */
.section-card {
    background: #142238;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #263b59;
    margin-bottom: 15px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    min-height: 45px;
    width: 100%;
}

.stButton > button:hover {
    background: #1d4ed8;
    border: 1px solid #60a5fa;
}

/* Input labels */
label, .stMarkdown p {
    color: #dbeafe;
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #17243a;
    border-color: #38516f;
}

/* Divider */
hr {
    border-color: #263b59;
}

/* Sidebar navigation */
section[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 12px;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    data = joblib.load("final_predictive_maintenance_model.pkl")
    return data["model"], data["threshold"]


model, threshold = load_model()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "latest" not in st.session_state:
    st.session_state.latest = None


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown(
    """
    <h2 style="color:#60a5fa !important;">
    ⚙️ Predictive AI
    </h2>
    <p style="color:#9caec7 !important;">
    Industrial Machine Monitoring
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Prediction History"]
)

st.sidebar.divider()

st.sidebar.caption("AI-POWERED MACHINE MONITORING")
st.sidebar.caption("Model: Random Forest")


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    # Header
    st.markdown(
        """
        <div style="padding: 10px 0 20px 0;">
            <h1 style="font-size:38px;">
                ⚙️ Predictive Maintenance AI
            </h1>
            <p style="color:#94a3b8 !important; font-size:16px;">
                Intelligent machine failure prediction and monitoring
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # KPI CARDS
    col1, col2, col3, col4 = st.columns(4)

    cards = [
        ("AI MODEL", "Random Forest"),
        ("INPUT FEATURES", "06"),
        ("DECISION THRESHOLD", f"{threshold * 100:.0f}%"),
        ("TOTAL PREDICTIONS", str(len(st.session_state.history)))
    ]

    for col, (label, value) in zip(
        [col1, col2, col3, col4], cards
    ):
        with col:
            st.markdown(
                f"""
                <div class="kpi">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    # MACHINE INPUT SECTION
    st.markdown(
        """
        <h2>🔧 Machine Parameters</h2>
        <p style="color:#94a3b8 !important;">
        Enter the machine operating parameters to analyse its condition.
        </p>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("### 🌡️ Temperature & Machine Type")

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

        st.markdown("### ⚙️ Operating Conditions")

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

    # ANALYZE BUTTON
    _, button_col, _ = st.columns([1, 2, 1])

    with button_col:

        analyze = st.button(
            "🔍 ANALYZE MACHINE",
            type="primary",
            use_container_width=True
        )

    if analyze:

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

    # --------------------------------------------------
    # PREDICTION RESULT
    # --------------------------------------------------

    if st.session_state.latest is not None:

        result = st.session_state.latest
        probability = result["probability"]

        st.divider()

        st.markdown("## 📊 Machine Analysis Result")

        result_col, gauge_col = st.columns([1, 1.4])

        with result_col:

            st.markdown(
                """
                <div class="section-card">
                    <p style="color:#94a3b8 !important;">
                    FAILURE PROBABILITY
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Estimated Failure Probability",
                f"{probability * 100:.2f}%"
            )

            if result["prediction"] == "Potential Machine Failure":

                st.error("⚠️ Potential Machine Failure")

                st.warning(
                    "The model has identified an elevated failure risk. "
                    "Inspect the machine and follow your maintenance procedure."
                )

            else:

                st.success("✅ Normal Machine")

                st.info(
                    "The model has not identified a failure risk above "
                    "the configured decision threshold."
                )

            st.caption(
                "Prediction is a model estimate and not a guarantee "
                "of actual machine condition."
            )

        with gauge_col:

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%"},
                    title={
                        "text": "Machine Failure Probability",
                        "font": {"color": "white", "size": 18}
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickcolor": "white"
                        },
                        "bar": {"color": "#60a5fa"},
                        "bgcolor": "#17243a",
                        "bordercolor": "#304968",
                        "steps": [
                            {
                                "range": [0, threshold * 100],
                                "color": "#164e63"
                            },
                            {
                                "range": [threshold * 100, 100],
                                "color": "#7f1d1d"
                            }
                        ],
                        "threshold": {
                            "line": {
                                "color": "white",
                                "width": 3
                            },
                            "value": threshold * 100
                        }
                    }
                )
            )

            fig.update_layout(
                paper_bgcolor="#0b1220",
                font_color="white",
                height=320,
                margin=dict(t=70, b=20, l=30, r=30)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# --------------------------------------------------
# PREDICTION HISTORY PAGE
# --------------------------------------------------

elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.markdown(
        """
        <p style="color:#94a3b8 !important;">
        Review and download the machine predictions made during this session.
        </p>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        total = len(history_df)
        failures = (
            history_df["Prediction"] == "Potential Machine Failure"
        ).sum()
        normal = total - failures

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Analyses", total)
        col2.metric("Normal Predictions", normal)
        col3.metric("Failure Risk Predictions", failures)

        st.divider()

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction History",
            csv,
            "prediction_history.csv",
            "text/csv"
        )

        st.divider()

        if st.button("🗑️ Clear Prediction History"):

            st.session_state.history = []
            st.session_state.latest = None
            st.rerun()

    else:

        st.info(
            "No predictions available yet. "
            "Go to the Dashboard and analyse a machine first."
        )
