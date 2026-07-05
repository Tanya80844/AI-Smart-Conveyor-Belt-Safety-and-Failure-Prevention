from openai import OpenAI
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import streamlit as st
import joblib
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import time

# =========================
# SAMPLING CONFIGURATION
# =========================
SAMPLING_RATE = 1.0      # Hz
SAMPLING_INTERVAL = 1   # seconds

HISTORY_FILE = "conveyor_history.csv"

if os.path.exists(HISTORY_FILE):
    history_df = pd.read_csv(HISTORY_FILE)
else:
    history_df = pd.DataFrame(columns=[
        "time",
        "conveyor_id",
        "area_temp",
        "motor_temp",
        "rpm",
        "load_stress",
        "belt_wear",
        "failure_risk_percent",
        "status",
    ])

# =====================================
# AI CONFIGURATION
# =====================================
client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio"
)

@st.cache_resource
def load_vector_db():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(
        "faiss_index",
        embedding_model,
        allow_dangerous_deserialization=True,
    )


try:
    vector_db = load_vector_db()
except Exception:
    vector_db = None

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="AI Conveyor Safety System",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# GLOBAL DARK THEME + CSS
# =========================
st.markdown(
    """
<style>
html, body, [class*="css"], .stApp {
    background: radial-gradient(1200px 600px at 10% -10%, #1e293b 0%, transparent 60%),
                radial-gradient(1000px 500px at 110% 10%, #0b1220 0%, transparent 60%),
                linear-gradient(135deg, #05070d 0%, #0b1220 50%, #0f172a 100%) !important;
    color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1220 0%, #0f172a 100%) !important;
    border-right: 1px solid rgba(148,163,184,0.08);
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-baseweb="input"] > div {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid rgba(56,189,248,0.35) !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] input::placeholder,
section[data-testid="stSidebar"] textarea::placeholder { color: #94a3b8 !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: #f8fafc !important; }
div[data-baseweb="popover"] [role="listbox"],
div[data-baseweb="popover"] li {
    background-color: #1e293b !important;
    color: #f8fafc !important;
}
div[data-baseweb="popover"] li:hover { background-color: #334155 !important; }

h1, h2, h3, h4 { color: #f8fafc !important; letter-spacing: 0.3px; }
h1 {
    background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 800 !important;
}

.kpi-card {
    background: linear-gradient(145deg, rgba(30,41,59,0.85), rgba(15,23,42,0.9));
    padding: 18px 20px;
    border-radius: 18px;
    border: 1px solid rgba(99,102,241,0.18);
    box-shadow: 0 8px 24px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.04);
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
    min-height: 150px;
    display: flex;
    align-items: center;
    gap: 14px;
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: rgba(56,189,248,0.5);
    box-shadow: 0 14px 34px rgba(56,189,248,0.2);
}
.kpi-icon {
    width: 58px;
    height: 58px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.7rem;
    flex-shrink: 0;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.15);
}
.kpi-body { display: flex; flex-direction: column; gap: 2px; }
.kpi-label { color: #94a3b8; font-size: 0.92rem; font-weight: 500; }
.kpi-value { color: #f8fafc; font-size: 1.9rem; font-weight: 800; line-height: 1.1; }
.kpi-delta { color: #10b981; font-size: 0.88rem; font-weight: 600; margin-top: 2px; }
.kpi-delta.neg { color: #ef4444; }
.kpi-sub { color: #64748b; font-size: 0.78rem; margin-top: 2px; }
.ic-purple { background: linear-gradient(135deg,#7c3aed,#a855f7); color:#fff; }
.ic-orange { background: linear-gradient(135deg,#ea580c,#f97316); color:#fff; }
.ic-blue   { background: linear-gradient(135deg,#0284c7,#38bdf8); color:#fff; }
.ic-pink   { background: linear-gradient(135deg,#db2777,#f472b6); color:#fff; }
.ic-green  { background: linear-gradient(135deg,#059669,#10b981); color:#fff; }

.panel {
    background: linear-gradient(145deg, rgba(20,28,46,0.85), rgba(11,18,32,0.9));
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.35);
}
.panel-title { font-size: 1.05rem; font-weight: 700; color:#f1f5f9; margin-bottom: 10px; }

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #3b82f6 50%, #06b6d4 100%);
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 1.2rem !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 20px rgba(59,130,246,0.35);
    transition: all .25s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px);
    filter: brightness(1.1);
    box-shadow: 0 10px 28px rgba(99,102,241,0.55);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(15,23,42,0.6);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(148,163,184,0.1);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #94a3b8 !important;
    border-radius: 10px;
    padding: 10px 18px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg,#6366f1,#3b82f6) !important;
    color: white !important;
    box-shadow: 0 4px 14px rgba(59,130,246,0.4);
}

.status-card {
    padding: 16px 20px;
    border-radius: 14px;
    text-align: center;
    font-size: 1.05rem;
    font-weight: 700;
    margin: 6px 0 14px 0;
    letter-spacing: 0.5px;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.08);
}
.status-card:hover {
    transform: scale(1.02);
    transition: 0.3s ease;
}
.healthy {
    background: linear-gradient(135deg,#059669,#10b981,#34d399);
    color:#fff;
    box-shadow: 0 10px 30px rgba(16,185,129,0.35);
}
.warning {
    background: linear-gradient(135deg,#b45309,#f59e0b,#fbbf24);
    color:#1f2937;
    box-shadow: 0 10px 30px rgba(245,158,11,0.35);
}
.danger {
    background: linear-gradient(135deg,#991b1b,#ef4444,#f87171);
    color:#fff;
    box-shadow: 0 10px 30px rgba(239,68,68,0.45);
    animation: pulseGlow 1.6s ease-in-out infinite;
}
@keyframes pulseGlow {
    0%,100% { box-shadow: 0 10px 30px rgba(239,68,68,0.45); }
    50%     { box-shadow: 0 14px 44px rgba(239,68,68,0.85); }
}

.hs-row { display:flex; gap:12px; margin-top: 10px; margin-bottom: 6px; }
.hs-box {
    flex:1;
    background: linear-gradient(145deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(56,189,248,0.35);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.35);
}
.hs-label {
    color:#cbd5e1;
    font-size:0.95rem;
    font-weight:600;
    display:flex;
    align-items:center;
    gap:6px;
    letter-spacing:0.3px;
}
.hs-value {
    color:#ffffff;
    font-size:2rem;
    font-weight:800;
    margin-top:6px;
    text-shadow: 0 2px 8px rgba(56,189,248,0.35);
}
.hs-status {
    display:flex;
    align-items:center;
    gap:8px;
    font-size:1.5rem;
    font-weight:800;
    margin-top:6px;
    color:#10b981;
    text-shadow: 0 2px 8px rgba(16,185,129,0.45);
}
.hs-status.warn { color:#fbbf24; text-shadow: 0 2px 8px rgba(251,191,36,0.45); }
.hs-status.bad  { color:#f87171; text-shadow: 0 2px 8px rgba(248,113,113,0.45); }

.alert-chip {
    padding: 12px 14px;
    border-radius: 12px;
    margin: 8px 0;
    color: white;
    font-weight: 600;
    border: 1px solid rgba(255,255,255,0.1);
    display:flex;
    align-items:flex-start;
    gap:10px;
    transition: transform .2s ease;
}
.alert-chip:hover { transform: translateX(3px); }
.alert-chip .ic { font-size: 1.4rem; line-height: 1; margin-top: 2px; }
.alert-chip .tt { font-size: 0.95rem; }
.alert-chip .ms { font-size: 0.8rem; opacity: 0.85; margin-top: 2px; font-weight: 500; }
.chip-danger  { background: linear-gradient(135deg, rgba(239,68,68,0.18), rgba(153,27,27,0.32)); border-color: rgba(239,68,68,0.5); }
.chip-warning { background: linear-gradient(135deg, rgba(245,158,11,0.16), rgba(180,83,9,0.28)); border-color: rgba(245,158,11,0.5); }
.chip-ok      { background: linear-gradient(135deg, rgba(16,185,129,0.16), rgba(5,150,105,0.28)); border-color: rgba(16,185,129,0.5); }

hr { border-color: rgba(148,163,184,0.15) !important; }

.live-dot {
    display:inline-block;
    width:10px;
    height:10px;
    border-radius:50%;
    background:#10b981;
    margin-right:6px;
    box-shadow:0 0 0 0 rgba(16,185,129,0.7);
    animation: livepulse 1.4s infinite;
}
@keyframes livepulse {
    0%   { box-shadow: 0 0 0 0 rgba(16,185,129,0.7); }
    70%  { box-shadow: 0 0 0 12px rgba(16,185,129,0); }
    100% { box-shadow: 0 0 0 0 rgba(16,185,129,0); }
}
.status-pill {
    padding:14px 18px;
    border-radius:14px;
    background:rgba(15,23,42,0.6);
    border:1px solid rgba(148,163,184,0.12);
    margin-bottom: 8px;
}
.status-pill .lbl { color:#94a3b8; font-size:0.8rem; }
.status-pill .val { color:#f1f5f9; font-size:1.5rem; font-weight:800; }
.status-pill .sub { color:#64748b; font-size:0.78rem; }
.bot-reply {
    background: linear-gradient(145deg, rgba(15,23,42,0.9), rgba(30,41,59,0.75));
    border: 1px solid var(--reply-border, #10b981);
    border-radius: 14px;
    padding: 16px 18px;
    color: #e2e8f0;
    line-height: 1.55;
}
</style>
""",
    unsafe_allow_html=True,
)

PLOTLY_TEMPLATE = "plotly_dark"
TRANSPARENT = "rgba(0,0,0,0)"

# =========================
# MODEL
# =========================
@st.cache_resource
def load_model():
    return joblib.load("predictive_model.pkl")


model = load_model()

# =========================
# SESSION
# =========================
if "history" not in st.session_state:
    st.session_state.history = []
if "has_prediction" not in st.session_state:
    st.session_state.has_prediction = False

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("⚙️ Conveyor Parameters")
    conveyor_id = st.text_input("Conveyor ID", "CB-001")
    conveyor_type = st.selectbox(
        "Conveyor Capacity Type",
        ["Light Duty (L)", "Medium Duty (M)", "Heavy Duty (H)"],
        index=1,
    )
    mtype = "L" if "Light" in conveyor_type else "M" if "Medium" in conveyor_type else "H"

    st.subheader("🌡️ Temperature")
    air_temp_c = st.slider("Conveyor Area Temp (°C)", -20, 80, 41)
    process_temp_c = st.slider("Conveyor Motor Temp (°C)", -20, 100, 68)
    air_temp = air_temp_c
    process_temp = process_temp_c


    st.subheader("⚡ Mechanical")
    rpm = st.slider("Motor RPM", 1000, 3000, 2190)
    torque = st.slider("Load Stress", 0, 100, 55)
    tool_wear = st.slider("Belt Wear Level", 0, 300, 144)

    st.subheader("📡 Data Acquisition")

    st.metric(
        "Sampling Rate",
        f"{SAMPLING_RATE} Hz"
    )


    st.caption(
        f"1 sample every {SAMPLING_INTERVAL} seconds"
    )


    st.divider()
    auto_refresh = st.toggle("🔄 Auto Refresh (1s)", value=False)
    predict_btn = st.button("🚀 Predict Conveyor Health", use_container_width=True, type="primary")

# =========================
# HEADER
# =========================
hcol1, hcol2, hcol3 = st.columns([3, 1.1, 1.1])
with hcol1:
    st.title("🚀 AI Smart Conveyor Belt Safety & Failure Prevention")
    st.caption("Real-time conveyor monitoring • AI failure prediction • Industrial safety alerts")
with hcol2:
    st.markdown(
        """
        <div class="status-pill">
            <div class="lbl">SYSTEM ONLINE</div>
            <div class="val">Operational</div>
            <div class="sub">All systems operational</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="status-pill">
            <div class="val" style="font-size:1rem;"><span class="live-dot"></span>⚡ LIVE AI MONITORING ACTIVE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hcol3:
    st.markdown(
        f"""
        <div class="status-pill">
            <div class="lbl">⏱️ Last Update</div>
            <div class="val">{datetime.now().strftime('%H:%M:%S')}</div>
            <div class="sub">{datetime.now().strftime('%b %d, %Y')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# =========================
# KPI ROW
# =========================
def kpi_card(icon, icon_class, label, value, delta, baseline_label="Normal Range"):
    sign = "↑" if delta >= 0 else "↓"
    cls = "" if delta >= 0 else " neg"
    return f"""
    <div class="kpi-card">
        <div class="kpi-icon {icon_class}">{icon}</div>
        <div class="kpi-body">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta{cls}">{sign} {delta:+.1f}</div>
            <div class="kpi-sub">{baseline_label}</div>
        </div>
    </div>
    """


# =========================
# DYNAMIC SAFE THRESHOLDS
# =========================
if mtype == "L":
    safe_area_temp, safe_motor_temp, safe_rpm, safe_load, safe_wear = 36.85, 51.85, 1800, 45, 120
elif mtype == "M":
    safe_area_temp, safe_motor_temp, safe_rpm, safe_load, safe_wear = 46.85, 66.85, 2500, 70, 200
else:
    safe_area_temp, safe_motor_temp, safe_rpm, safe_load, safe_wear = 56.85, 76.85, 3000, 90, 260

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(kpi_card("🌡️", "ic-purple", "Area Temp", f"{air_temp} °C" , air_temp - safe_area_temp, "Safe Threshold"), unsafe_allow_html=True)
with k2:
    st.markdown(kpi_card("🔥", "ic-orange", "Motor Temp", f"{process_temp} °C", process_temp - safe_motor_temp, "Safe Threshold"), unsafe_allow_html=True)
with k3:
    st.markdown(kpi_card("⏱️", "ic-blue", "Motor RPM", f"{rpm}", rpm - safe_rpm, "Safe Threshold"), unsafe_allow_html=True)
with k4:
    st.markdown(kpi_card("👜", "ic-pink", "Load Stress", f"{torque}", torque - safe_load, "Safe Threshold"), unsafe_allow_html=True)
with k5:
    st.markdown(kpi_card("⚙️", "ic-green", "Belt Wear", f"{tool_wear}", tool_wear - safe_wear, "Safe Threshold"), unsafe_allow_html=True)

st.write("")

# =========================
# INPUT / PREDICT
# =========================
type_l, type_m, type_h = int(mtype == "L"), int(mtype == "M"), int(mtype == "H")
input_data = np.array([[air_temp, process_temp, rpm, torque, tool_wear, type_h, type_l, type_m]])

if predict_btn or auto_refresh:
    with st.spinner("🔎 Analyzing conveyor telemetry..."):
        prediction = int(model.predict(input_data)[0])
        probability = float(model.predict_proba(input_data)[0][1])

        

    st.session_state.has_prediction = True
    st.session_state.last_prediction = prediction
    st.session_state.last_probability = probability
    st.session_state.last_inputs = {
        "air_temp": air_temp,
        "process_temp": process_temp,
        "rpm": rpm,
        "torque": torque,
        "tool_wear": tool_wear,
    }

    new_row = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "conveyor_id": conveyor_id,
        "area_temp": air_temp_c,
        "motor_temp": process_temp_c,
        "rpm": rpm,
        "load_stress": torque,
        "belt_wear": tool_wear,
        "failure_risk_percent": round(probability * 100, 2),
        "status": "Failure Risk" if prediction == 1 else "Healthy",
    }
    st.session_state.history.append(new_row)
    history_df = pd.concat([history_df, pd.DataFrame([new_row])], ignore_index=True)
    history_df.to_csv(HISTORY_FILE, index=False)

if not st.session_state.has_prediction:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">👉 Adjust the parameters in the sidebar, then click 🚀 Predict Conveyor Health to view the analysis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    prediction = st.session_state.last_prediction
    probability = st.session_state.last_probability
    li = st.session_state.last_inputs
    air_temp_r = li["air_temp"]
    process_temp_r = li["process_temp"]
    rpm_r = li["rpm"]
    torque_r = li["torque"]
    tool_wear_r = li["tool_wear"]

    # Dynamic health score
    health_score = (1 - probability) * 100

    health_score = max(0, min(100, health_score))

    if health_score < 40:
        status_txt = "🔴 CRITICAL"
        status_cls = "bad"
    elif health_score < 70:
        status_txt = "🟡 WATCH"
        status_cls = "warn"
    else:
        status_txt = "🟢 SAFE"
        status_cls = "good"

    c1, c2, c3 = st.columns([1.05, 1.1, 1])

    # ----- HEALTH ANALYSIS -----
    with c1:
        st.markdown("### SYSTEM HEALTH SCORE")
        score_color = "#10b981" if health_score > 70 else "#f59e0b" if health_score > 40 else "#ef4444"

        st.markdown(
            f"""
            <div class="hs-box" style="border-color:{score_color};">
                <div class="hs-label">Overall Score</div>
                <div class="hs-value" style="color:{score_color};">{health_score:.2f}/100</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">📊 Conveyor Health Analysis</div>', unsafe_allow_html=True)

        if prediction == 1:
            if health_score < 40:
                st.markdown('<div class="status-card danger">🚨 HIGH CONVEYOR FAILURE RISK</div>', unsafe_allow_html=True)
            elif health_score < 70:
                st.markdown('<div class="status-card warning">⚠️ CONVEYOR REQUIRES MONITORING</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-card healthy">✅ CONVEYOR OPERATING NORMALLY</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-card healthy">✅ CONVEYOR OPERATING NORMALLY</div>', unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="hs-status {status_cls}">{status_txt}</div>
            """,
            unsafe_allow_html=True,
        )

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(100 - health_score,2),
            number={"suffix": "%","valueformat": ".2f","font": {"size": 40, "color": "#f8fafc"}},
    
            title={"text": "Overall Conveyor Risk (%)", "font": {"size": 16, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "white"},
                "steps": [
                    {"range": [0, 30], "color": "#059669"},
                    {"range": [30, 70], "color": "#f59e0b"},
                    {"range": [70, 100], "color": "#ef4444"},
                ],
            },
        ))
        gauge.update_layout(paper_bgcolor=TRANSPARENT, font={"color": "#f1f5f9"}, height=300)
        st.plotly_chart(gauge, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ----- RADAR -----
    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">🎯 Operational Health Radar</div>', unsafe_allow_html=True)

        norms = {
          "Area Temp": (air_temp_r / safe_area_temp) * 100,
          "Motor Temp": (process_temp_r / safe_motor_temp) * 100,
          "RPM": (rpm_r / safe_rpm) * 100,
          "Load Stress": (torque_r / safe_load) * 100,
          "Belt Wear": (tool_wear_r / safe_wear) * 100,
       }

        safe_norms = {
          "Area Temp": 100,
          "Motor Temp": 100,
          "RPM": 100,
          "Load Stress": 100,
          "Belt Wear": 100,
       }
  

        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(
            r=list(norms.values()),
            theta=list(norms.keys()),
            fill="toself",
            name="Current",
            line=dict(color="#38bdf8", width=3),
            fillcolor="rgba(56,189,248,0.35)",
        ))
        radar.add_trace(go.Scatterpolar(
            r=list(safe_norms.values()),
            theta=list(safe_norms.keys()),
            fill="toself",
            name="Safe Threshold",
            line=dict(color="#10b981", width=2, dash="dot"),
            fillcolor="rgba(16,185,129,0.05)",
        ))
        radar.update_layout(
            polar=dict(
                bgcolor=TRANSPARENT,
                domain=dict(x=[0.05, 0.95], y=[0.18, 0.92]),
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    color="#f1f5f9",
                    gridcolor="rgba(148,163,184,0.25)",
                    tickfont=dict(size=10),
                ),
                angularaxis=dict(
                    color="#f1f5f9",
                    gridcolor="rgba(148,163,184,0.25)",
                    tickfont=dict(size=13, color="#f8fafc"),
                ),
            ),
            paper_bgcolor=TRANSPARENT,
            plot_bgcolor=TRANSPARENT,
            font={"color": "#f1f5f9"},
            height=560,
            margin=dict(l=80, r=80, t=40, b=70),
            legend=dict(orientation="h", yanchor="bottom", y=-0.05, xanchor="center", x=0.5),
        )
        st.plotly_chart(radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ----- ALERTS -----
    with c3:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">⚠️ Smart Safety Alerts</div>', unsafe_allow_html=True)

        alerts = []
        if process_temp_r > safe_motor_temp:
            alerts.append(("chip-danger", "🔥", "Conveyor Motor Overheating", "Reduce operational load immediately"))
        if air_temp_r > safe_area_temp:
            alerts.append(("chip-warning", "🌡️", "Area Overheating", "Cooling inspection required"))
        if rpm_r > safe_rpm:
            alerts.append(("chip-warning", "⚙️", "High Motor RPM", "Inspect motor speed control"))
        if torque_r > safe_load:
            alerts.append(("chip-danger", "⚡", "Conveyor Overload Warning", "Load exceeds safe operational limit"))
        if tool_wear_r > safe_wear:
            alerts.append(("chip-warning", "🛠️", "Preventive Maintenance Required", "Schedule conveyor maintenance"))
        if not alerts:
            alerts.append(("chip-ok", "✅", "All parameters within safe limits", "Continue normal operation"))

        for cls, icon, title, msg in alerts:
            st.markdown(
                f"""
                <div class="alert-chip {cls}">
                    <div class="ic">{icon}</div>
                    <div>
                        <div class="tt">{title}</div>
                        <div class="ms">{msg}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="panel" style="margin-top:14px;">
                <div class="panel-title">🧠 AI Insight</div>
                <p>Sampling Rate: <b>{SAMPLING_RATE} Hz</b> (1 sample every {SAMPLING_INTERVAL} sec)</p>
                <p>Motor temperature is <b>{process_temp_r:.1f}°C</b></p>
                <p>Load stress currently at <b>{torque_r}</b></p>
                <p>Motor RPM running at <b>{rpm_r}</b></p>
                <p>Belt wear level: <b>{tool_wear_r}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")

    # ----- OPERATIONAL BAR -----
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">📊 Conveyor Operational Analysis</div>', unsafe_allow_html=True)
    st.markdown("<h3>⚡ AI Conveyor Performance Matrix</h3>", unsafe_allow_html=True)

    metric_names = ["Area Temp", "Motor Temp", "RPM", "Load", "Wear"]
    current_vals = [
       air_temp_r,
       process_temp_r,
       rpm_r / 30,
       torque_r,
       tool_wear_r / 2,

    ]
    safe_vals = [
       safe_area_temp,
       safe_motor_temp,
       safe_rpm / 30,
       safe_load,
       safe_wear / 2,
    ]


    colors = []
    for c, s in zip(current_vals, safe_vals):
        if c > s:
            colors.append("#ef4444")
        elif c > s * 0.85:
            colors.append("#f59e0b")
        else:
            colors.append("#10b981")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=metric_names,
        y=current_vals,
        mode="lines+markers+text",
        name="Current",
        line=dict(color="#38bdf8", width=6, shape="spline"),
        marker=dict(size=18, color=colors, line=dict(color="white", width=2)),
        text=[f"{v:.0f}" for v in current_vals],
        textposition="top center",
    ))
    fig.add_trace(go.Scatter(
        x=metric_names,
        y=safe_vals,
        mode="lines",
        name="Safe Limit",
        line=dict(color="#22c55e", width=3, dash="dot"),
    ))
    fig.update_layout(
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor="rgba(15,23,42,0)",
        height=470,
        margin=dict(l=20, r=20, t=20, b=20),
        font=dict(color="#f8fafc", size=14),
        xaxis=dict(showgrid=False, tickfont=dict(size=13)),
        yaxis=dict(gridcolor="rgba(148,163,184,.12)", zeroline=False),
        legend=dict(orientation="h", y=1.12, x=0.72),
        hoverlabel=dict(bgcolor="#0f172a", font_size=14, font_color="#f8fafc"),
    )
    st.plotly_chart(fig, use_container_width=True, key="premium_graph")
    st.markdown('</div>', unsafe_allow_html=True)

    # =====================================
    # AI CHATBOT SECTION
    # =====================================
    st.write("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">💬 AI Conveyor Assistant</div>', unsafe_allow_html=True)
    st.caption("Ask AI about conveyor health, alerts, maintenance, overload, RPM, belt wear, etc.")

    _chat_col1, _chat_col2 = st.columns([2, 1])
    with _chat_col1:
        user_question = st.text_input("Ask your question:", key="ai_question")
    with _chat_col2:
        example_questions = [
            "Why is conveyor overload warning showing?",
            "Explain current conveyor condition",
            "Is the conveyor safe to operate?",
            "What maintenance is required?",
            "Why is motor temperature high?",
            "Explain belt wear condition",
        ]
        selected_question = st.selectbox(
            "Quick Questions",
            ["Select Example Question"] + example_questions,
        )

        unsafe_params = []

        if air_temp_r > safe_area_temp:
           unsafe_params.append(
                f"Area Temperature ({air_temp_r:.1f}°C) exceeds threshold ({safe_area_temp:.1f}°C)"
           )

        if process_temp_r > safe_motor_temp:
            unsafe_params.append(
                 f"Motor Temperature ({process_temp_r:.1f}°C) exceeds threshold ({safe_motor_temp:.1f}°C)"
          )

        if rpm_r > safe_rpm:
            unsafe_params.append(
                 f"Motor RPM ({rpm_r}) exceeds threshold ({safe_rpm})"
         )

        if torque_r > safe_load:
            unsafe_params.append(
                f"Load Stress ({torque_r}) exceeds threshold ({safe_load})"
           )

        if tool_wear_r > safe_wear:
            unsafe_params.append(
                 f"Belt Wear ({tool_wear_r}) exceeds threshold ({safe_wear})"
            )

        unsafe_text = (
            "\n".join(unsafe_params)
             if unsafe_params
             else "No parameters currently exceed their safe thresholds."
        )
     

    if selected_question != "Select Example Question":
        user_question = selected_question

    if user_question:
        _prob = st.session_state.get("last_probability", 0.0)
        _status_txt = "🔴 CRITICAL" if _prob > 0.7 else "🟡 WATCH" if _prob > 0.3 else "🟢 SAFE"

        if client is None:
            st.error("Chatbot Error: Set OPENROUTER_API_KEY in your environment before using the AI assistant.")
        elif vector_db is None:
            st.error("Chatbot Error: FAISS index was not loaded. Check that the faiss_index folder exists.")
        else:
            with st.spinner("🤖 AI analyzing conveyor system..."):
                docs = vector_db.similarity_search(user_question, k=2)
                rag_context = "\n".join([doc.page_content for doc in docs])

                prompt = f"""
You are an expert industrial AI assistant for smart conveyor belt predictive maintenance.

REFERENCE MANUAL DATA:
{rag_context}

CURRENT CONVEYOR DATA:
Conveyor Type: {conveyor_type}
Area Temperature: {air_temp_r:.1f} °C
Motor Temperature: {process_temp_r:.1f} °C
Motor RPM: {rpm_r}
Load Stress: {torque_r}
Belt Wear: {tool_wear_r}

Safe Thresholds:
Safe Area Temp: {safe_area_temp:.1f} °C
Safe Motor Temp: {safe_motor_temp:.1f} °C
Safe RPM: {safe_rpm}
Safe Load: {safe_load}
Safe Belt Wear: {safe_wear}
Unsafe Parameters:
{unsafe_text}

Failure Probability: {_prob * 100:.2f}%
Current System Status: {_status_txt}

USER QUESTION: {user_question}

Instructions:
- Use only the Unsafe Parameters list provided.
- Do not perform your own threshold comparisons.
- If no parameter exceeds its threshold but failure probability is high, explain that the ML model predicts elevated risk based on combined patterns and historical data.
- Suggest maintenance actions.
- Use simple professional language.
- Answer in 5-8 lines maximum.
"""
                try:
                    response = client.chat.completions.create(
                        model="meta-llama-3.1-8b-instruct",
                        messages=[
                            {
                                "role": "system",
                                "content": "You are an industrial AI assistant for conveyor belt predictive maintenance.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.7,
                    )
                    reply = response.choices[0].message.content
                    st.markdown("### 🤖 AI Analysis")

                    if health_score < 40:
                        border = "#ef4444"
                    elif health_score < 70:
                        border = "#f59e0b"
                    else:
                        border = "#10b981"

                    st.markdown(
                        f"""
                        <div class="bot-reply" style="--reply-border:{border};">
                            {reply}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                except Exception as e:
                    st.error(f"Chatbot Error: {e}")

    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# TABS
# =========================
st.write("")
tab1, tab2, tab3 = st.tabs(["📜 History", "📈 Trends", "ℹ️ About"])

with tab1:
    if os.path.exists(HISTORY_FILE):
        hist_df = pd.read_csv(HISTORY_FILE)
    else:
        hist_df = pd.DataFrame()

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    if not hist_df.empty:
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
    else:
        st.info("No predictions yet. Click **Predict Conveyor Health** in the sidebar.")

    cc1, cc2 = st.columns(2)
    with cc1:
        csv = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Report",
            csv,
            "conveyor_predictions.csv",
            "text/csv",
            use_container_width=True,
        )
    with cc2:
        if st.button("🗑️ Clear History", use_container_width=True):
            history_df = pd.DataFrame(columns=[
                "time",
                "conveyor_id",
                "area_temp",
                "motor_temp",
                "rpm",
                "load_stress",
                "belt_wear",
                "failure_risk_percent",
                "status",
            ])
            history_df.to_csv(HISTORY_FILE, index=False)
            st.session_state.history = []
            st.success("History Cleared")
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    if len(st.session_state.history) > 1:
        hdf = pd.DataFrame(st.session_state.history)
        figt = px.line(
            hdf,
            x="time",
            y="failure_risk_percent",
            markers=True,
            title="Conveyor Failure Risk Trend (%)",
            color_discrete_sequence=["#f472b6"],
            template=PLOTLY_TEMPLATE,
        )
        figt.update_traces(line=dict(width=3), marker=dict(size=10, line=dict(width=2, color="#fff")))
        figt.update_layout(
            paper_bgcolor=TRANSPARENT,
            plot_bgcolor=TRANSPARENT,
            font={"color": "#e2e8f0"},
            height=420,
            xaxis=dict(gridcolor="rgba(148,163,184,0.1)"),
            yaxis=dict(gridcolor="rgba(148,163,184,0.1)"),
        )
        st.plotly_chart(figt, use_container_width=True)
    else:
        st.info("Run at least 2 predictions to view trends.")

with tab3:
    st.markdown("""
### About this Conveyor Monitoring System

- **Project:** AI-Based Smart Conveyor Belt Safety & Failure Prevention System
- **Model:** XGBoost Classifier trained using SMOTE-balanced data
- **Purpose:** Predict conveyor failure risk and generate industrial safety alerts
- **Inputs:** Temperature, RPM, Load Stress, Belt Wear, Conveyor Type
- **Sampling Rate:** 1.0 Hz (1 sample every second)
- **Built with:** Streamlit • Plotly • XGBoost • SMOTE • LM Studio

---

### 🔮 Future Sensor Integration

- Vibration Sensor
- Motor Current Sensor
- Belt Speed Sensor
- Load Cell
- PLC / SCADA Data Acquisition
- Real-Time Industrial Sensor Streaming

---

### 🤖 AI Features

- Failure Risk Prediction
- Health Score Calculation
- Smart Safety Alerts
- Operational Health Radar
- Historical Trend Monitoring
- RAG-based AI Conveyor Assistant
- Local LLM (Meta Llama 3.1 via LM Studio)

---

### 📐 Prediction Logic

This system uses an XGBoost machine learning model to predict the health and failure risk of a conveyor system.

**Input Parameters:**
- Area Temperature
- Motor Temperature
- Motor RPM
- Load Stress
- Belt Wear Index
- Conveyor Type (Light / Medium / Heavy)

These parameters are provided to the trained XGBoost model, which analyzes the operating conditions and calculates the probability of conveyor failure.

**Failure Probability:**
The model generates a failure probability score representing the likelihood of conveyor failure under the current operating conditions.

**Health Score Calculation:**

Health Score = (1 − Failure Probability) × 100

A higher health score indicates better conveyor condition and lower failure risk.

**Risk Calculation:**

Risk (%) = Failure Probability × 100

**Operational Health Radar:**

Radar values are normalized using:

Normalized Value = (Current Value / Safe Threshold) × 100

This helps compare all operational parameters on a common scale and identify abnormal conditions.

**Status Classification:**

🟢 SAFE → Health Score ≥ 70

🟡 WATCH → 40 ≤ Health Score < 70

🔴 CRITICAL → Health Score < 40

The system continuously evaluates these parameters and generates intelligent safety alerts for preventive maintenance and operational decision-making.
""")

st.write("---")
st.caption("🚀 Developed with XGBoost, SMOTE & Streamlit • Industrial Predictive Maintenance")

if auto_refresh:
    time.sleep(1)
    st.rerun()
