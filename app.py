import math
from datetime import datetime

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Predictive Maintenance AI", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at top right, #16324f 0%, #0b1220 45%); color:#e8eef7;}
[data-testid="stSidebar"] {background:#0e192b;}
h1,h2,h3,label,p {color:#e8eef7;}
[data-testid="stHeader"] {background:#0b1220;}
[data-testid="stHeader"] * {color:#e8eef7;}
[data-testid="stCaptionContainer"] p {color:#9caec7;}
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button,
[data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button,
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {
    background-color:#1d3150 !important; color:#e8eef7 !important;}
.stButton button p, .stDownloadButton button p,
[data-testid="stFormSubmitButton"] button p {color:#e8eef7 !important;}
[data-baseweb="select"] svg {fill:#e8eef7;}
[data-baseweb="popover"] li:hover {background-color:#2b4a73 !important;}
.hero {padding:22px 26px; border-radius:16px; margin-bottom:16px;
       background:linear-gradient(110deg,#12406b,#0f6b6b);}
.hero h1 {margin:0; padding:0; font-size:30px;}
.card {background:#14233a; border:1px solid #263b59; border-top:3px solid var(--c);
       border-radius:12px; padding:14px 18px; margin-bottom:10px;}
.card small {color:#9caec7;}
.card div {font-size:26px; font-weight:700; color:var(--c);}
.brand {text-align:center; padding:18px 8px; border-radius:16px; margin-bottom:18px;
        background:linear-gradient(140deg,#12406b,#0f6b6b);}
.brand span {display:block; font-size:42px;}
.brand b {display:block; font-size:21px;}
.brand b, .brand span {color:#ffffff !important;}
.brand small {color:#c5e8e4 !important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:10px;}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; padding:12px 14px;
        border-radius:12px; background:#17263f; border:1px solid #263b59;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        border-color:#2ee6c5; background:#163b4a;}
.status {margin-top:18px; padding:16px; border-radius:14px; text-align:center;
         border:2px solid var(--c);}
.status small {color:#9caec7;}
.status div {font-size:24px; font-weight:700; color:var(--c);}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    data = joblib.load("final_predictive_maintenance_model.pkl")
    return data["model"], data["threshold"]


model, threshold = load_model()
st.session_state.setdefault("history", [])
st.session_state.setdefault("latest", None)


def card(column, label, value, color="#60a5fa"):
    column.markdown(
        f'<div class="card" style="--c:{color}"><small>{label}</small><div>{value}</div></div>',
        unsafe_allow_html=True)


def style_chart(fig, height):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#e8eef7",
                      margin=dict(l=30, r=30, t=50, b=30))
    st.plotly_chart(fig, use_container_width=True, theme=None,
                    config={"displayModeBar": False})


def rule_checks(r):
    """Failure conditions as described for the AI4I 2020 dataset."""
    power = r["torque"] * r["speed"] * 2 * math.pi / 60
    diff = r["process"] - r["air"]
    strain = r["wear"] * r["torque"]
    limit = {"L": 11000, "M": 12000, "H": 13000}[r["type"]]
    return [
        ("Heat dissipation", diff < 8.6 and r["speed"] < 1380,
         f"{diff:.1f} K difference", "Check cooling and airflow"),
        ("Power", power < 3500 or power > 9000,
         f"{power:,.0f} W", "Adjust speed or load"),
        ("Overstrain", strain > limit,
         f"{strain:,.0f} of {limit:,} Nm·min", "Reduce torque or change tool"),
        ("Tool wear", r["wear"] >= 200,
         f"{r['wear']} min", "Plan a tool replacement"),
    ]


FIELDS = ("machine_type", "air", "process", "speed", "torque", "wear")
SCENARIOS = {
    "🟢 Healthy run": ("L", 300.0, 310.0, 1500, 40.0, 100),
    "🔥 Overheating": ("L", 302.0, 309.5, 1320, 50.0, 90),
    "⚡ Power overload": ("M", 300.0, 310.0, 2700, 45.0, 100),
    "🏋️ Overstrain": ("L", 298.0, 309.0, 1350, 62.0, 200),
    "🪛 Worn tool": ("H", 299.0, 310.0, 1500, 40.0, 220),
}
for key, default in zip(FIELDS, SCENARIOS["🟢 Healthy run"]):
    # re-assigning keeps the values when switching pages
    st.session_state[key] = st.session_state.get(key, default)


def load_scenario(name):
    for key, value in zip(FIELDS, SCENARIOS[name]):
        st.session_state[key] = value
    st.session_state.latest = None


def machine_view(r):
    """Animated machine diagram. Parts turn red when their rule check fails."""
    heat, power, strain, tool = ["#ff5d6c" if c[1] else "#2ee6c5" for c in rule_checks(r)]
    spin = f"{1500 / r['speed']:.2f}s" if r["speed"] else "0s"
    fins = "".join(f'<rect x="{92 + i * 24}" y="66" width="10" height="34" rx="4" fill="{heat}"/>'
                   for i in range(6))
    spokes = "".join(f'<rect x="-6" y="-46" width="12" height="46" rx="6" transform="rotate({a})"/>'
                     for a in range(0, 360, 60))
    components.html(f"""
<style>body{{margin:0;font:14px sans-serif}}
.spin{{animation:s {spin} linear infinite}} @keyframes s{{to{{transform:rotate(360deg)}}}}
@media (prefers-reduced-motion:reduce){{.spin{{animation:none}}}}
text{{fill:#e8eef7;text-anchor:middle}}</style>
<svg viewBox="0 0 640 260" width="100%" style="background:#101d31;border-radius:16px">
{fins}
<rect x="70" y="96" width="180" height="100" rx="18" fill="#1d3150" stroke="{power}" stroke-width="5"/>
<rect x="250" y="135" width="190" height="22" fill="{strain}"/>
<g transform="translate(340 146)"><g class="spin" fill="#8fb4e8">{spokes}<circle r="17"/></g></g>
<path d="M440 118h50v58h-50z" fill="#1d3150" stroke="#8fb4e8" stroke-width="3"/>
<path d="M490 130l80 16-80 16z" fill="{tool}"/>
<rect x="55" y="196" width="465" height="12" rx="6" fill="#2b4466"/>
<text x="160" y="45">Cooling</text><text x="160" y="151">Motor power</text>
<text x="340" y="232">Shaft load · {r['speed']} rpm</text><text x="535" y="108">Tool</text>
</svg>""", height=280)


def zone_map(r):
    """Speed against torque, with the safe power band from the rule checks."""
    speeds = list(range(1000, 3001, 50))
    curve = lambda watts: [watts * 60 / (2 * math.pi * n) for n in speeds]
    fig = go.Figure()
    fig.add_scatter(x=speeds, y=curve(3500), name="Minimum power",
                    line=dict(color="#fbbf24", dash="dash"))
    fig.add_scatter(x=speeds, y=curve(9000), name="Maximum power", fill="tonexty",
                    fillcolor="rgba(46,230,197,0.15)", line_color="#ff5d6c")
    fig.add_scatter(x=[r["speed"]], y=[r["torque"]], name="Your machine",
                    mode="markers", marker=dict(size=18, symbol="star", color="white"))
    fig.update_layout(title="Operating zone: keep the star inside the green band",
                      xaxis_title="Speed (rpm)", yaxis_title="Torque (Nm)")
    style_chart(fig, 380)


with st.sidebar:
    st.markdown('<div class="brand"><span>⚙️</span><b>Maintenance AI</b>'
                '<small>Machine health monitor</small></div>', unsafe_allow_html=True)
    page = st.radio("Menu", ["📊  Dashboard", "🕘  Prediction History"],
                    label_visibility="collapsed")
    status_box = st.empty()  # filled after any new prediction

if page.endswith("Dashboard"):
    st.markdown('<div class="hero"><h1>Machine Health Control Room</h1>'
                'Enter sensor readings to estimate failure risk.</div>',
                unsafe_allow_html=True)
    kpis = st.empty()  # filled last, so the count includes this run

    st.write("**Try a demo scenario**, then press Analyze Machine.")
    for column, name in zip(st.columns(len(SCENARIOS)), SCENARIOS):
        column.button(name, on_click=load_scenario, args=(name,), use_container_width=True)

    with st.form("inputs"):
        c1, c2, c3 = st.columns(3)
        machine_type = c1.selectbox("Machine Type", ["L", "M", "H"], key="machine_type")
        air = c1.number_input("Air Temperature (K)", 250.0, 350.0, key="air")
        process = c2.number_input("Process Temperature (K)", 250.0, 400.0, key="process")
        speed = c2.number_input("Rotational Speed (rpm)", 0, 5000, key="speed")
        torque = c3.number_input("Torque (Nm)", 0.0, 200.0, key="torque")
        wear = c3.number_input("Tool Wear (minutes)", 0, 500, key="wear")
        submitted = st.form_submit_button("🔍 Analyze Machine", type="primary")

    if submitted:
        X = pd.DataFrame([{
            "Type": machine_type, "Air temperature": air,
            "Process temperature": process, "Rotational speed": speed,
            "Torque": torque, "Tool wear": wear}])
        probability = float(model.predict_proba(X)[0][1])
        prediction = ("Potential Machine Failure" if probability >= threshold
                      else "Normal Machine")
        st.session_state.latest = {
            "probability": probability, "prediction": prediction,
            "type": machine_type, "air": air, "process": process,
            "speed": speed, "torque": torque, "wear": wear}
        st.session_state.history.append({
            "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "Machine Type": machine_type,
            "Failure Probability (%)": round(probability * 100, 2),
            "Prediction": prediction})

    with kpis.container():
        history = st.session_state.history
        alerts = sum(h["Prediction"] != "Normal Machine" for h in history)
        c1, c2, c3, c4 = st.columns(4)
        card(c1, "Model", "Random Forest")
        card(c2, "Alert threshold", f"{threshold:.0%}", "#fbbf24")
        card(c3, "Predictions", len(history), "#2dd4bf")
        card(c4, "Failure alerts", alerts, "#f87171")

    r = st.session_state.latest
    if r:
        p = r["probability"]
        failing = p >= threshold
        color = "#f87171" if failing else "#2dd4bf"
        st.subheader("🏭 Live machine view")
        machine_view(r)
        left, right = st.columns([3, 2])
        with left:
            style_chart(go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100,
                number={"suffix": "%"}, title={"text": "Failure probability"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                       "steps": [
                           {"range": [0, threshold * 100], "color": "#123c46"},
                           {"range": [threshold * 100, 100], "color": "#4c1d24"}]})), 320)
        with right:
            tone, message = (
                ("255,93,108", "⚠️ Potential Machine Failure. Inspect before further use.")
                if failing else
                ("16,185,129", "✅ Normal Machine. Continue routine monitoring."))
            st.markdown(f'<div style="background:rgba({tone},0.15);border:1px solid rgb({tone});'
                        f'border-radius:10px;padding:16px;color:#ffffff;font-weight:600">'
                        f'{message}</div>', unsafe_allow_html=True)
            st.caption("This is a model estimate, not a guarantee of machine condition.")

        st.subheader("Condition checks")
        st.caption("Fixed rules from the dataset description, separate from the model's score.")
        for column, (name, hit, reading, action) in zip(st.columns(4), rule_checks(r)):
            card(column, name, "Warning" if hit else "OK", "#f87171" if hit else "#2dd4bf")
            column.caption(f"{reading}. {action}." if hit else reading)
        zone_map(r)

else:
    st.title("📋 Prediction History")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        fig = go.Figure(go.Scatter(y=df["Failure Probability (%)"], mode="lines+markers",
                                   line_color="#60a5fa"))
        fig.add_hline(y=threshold * 100, line_dash="dash", line_color="#f87171")
        fig.update_layout(title="Failure probability by prediction (%)",
                          yaxis_range=[0, 105])
        style_chart(fig, 300)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download Prediction History",
                           df.to_csv(index=False).encode("utf-8"),
                           "prediction_history.csv", "text/csv")
        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.latest = None
            st.rerun()
    else:
        st.write("No predictions yet. Run one from the Dashboard.")

last = st.session_state.latest
if last is None:
    color, state, note = "#60a5fa", "Ready", "No analysis yet"
else:
    failing = last["probability"] >= threshold
    color, state = ("#ff5d6c", "Alert") if failing else ("#2ee6c5", "Normal")
    note = f"Failure probability {last['probability']:.1%}"
status_box.markdown(f'<div class="status" style="--c:{color}"><small>Latest machine status</small>'
                    f'<div>{state}</div><small>{note}</small></div>', unsafe_allow_html=True)
