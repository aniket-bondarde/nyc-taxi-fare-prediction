import streamlit as st
import numpy as np
import pandas as pd
import pickle
import time

# ─────────────────────────────
# PAGE CONFIG
# ─────────────────────────────
st.set_page_config( 
    page_title="NYC Taxi Fare Predictor",
    page_icon="🚕",
    layout="wide"
)

# ─────────────────────────────
# LOAD MODEL
# ─────────────────────────────
@st.cache_resource
def load_model():
    with open("../models/model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ─────────────────────────────
# FEATURE ORDER SAFETY
# ─────────────────────────────
FEATURE_COLUMNS = [
    'passenger_count', 'is_card', 'distance_km', 'hour', 'day',
    'pickup_jfk', 'dropoff_jfk', 'pickup_lga', 'dropoff_lga',
    'pickup_ewr', 'dropoff_ewr', 'is_rush_hour', 'is_night',
    'VendorID_2', 'RateCodeID_2', 'RateCodeID_3', 'RateCodeID_4',
    'RateCodeID_5', 'pickup_manhattan', 'dropoff_manhattan',
    'jfk_flat_fare_trip'
]

# ─────────────────────────────
# POLISHED CSS
# ─────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

:root {
    --neon: #00d4ff;
    --neon-dim: #0099cc;
    --neon-glow: rgba(0, 212, 255, 0.25);
    --neon-glow-strong: rgba(0, 212, 255, 0.6);
    --bg-primary: #050810;
    --bg-card: rgba(10, 15, 30, 0.75);
    --bg-input: #060a14;
    --border-color: #1e293b;
    --border-neon: rgba(0, 212, 255, 0.4);
    --text-primary: #f0f6fc;
    --text-secondary: #c8d6e5;
    --text-muted: #475569;
    --success: #00e676;
    --warning: #ffab00;
}

html, body, [class*="stApp"] {
    font-family: 'Inter', sans-serif !important;
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

.stApp {
    background: radial-gradient(circle at 50% 0%, #0a1a3a 0%, #050810 60%) !important;
}

.block-container {
    padding: 2rem 3rem !important;
    max-width: 1600px !important;
}

.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image: 
        linear-gradient(rgba(0, 212, 255, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 212, 255, 0.03) 1px, transparent 1px);
    background-size: 60px 60px;
    pointer-events: none;
    z-index: 0;
}

.panel {
    background: var(--bg-card);
    backdrop-filter: blur(20px);
    border: 1px solid var(--border-color);
    border-radius: 24px;
    padding: 32px;
    margin-bottom: 24px;
    position: relative;
    z-index: 1;
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
}

.panel:hover {
    border-color: var(--border-neon);
    box-shadow: 0 0 40px var(--neon-glow), 0 12px 40px rgba(0, 0, 0, 0.5);
}

.section-header {
    font-size: 14px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 3px;
    color: var(--neon);
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    gap: 12px;
    text-shadow: 0 0 10px var(--neon-glow);
}

.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--border-neon), transparent);
}

label, .st-cj label, [data-testid="stFormLabel"], 
.stSelectbox label, .stNumberInput label, .stRadio label {
    color: #c8d6e5 !important; 
    opacity: 1 !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    margin-bottom: 10px !important;
    display: inline-block !important;
}

.stSelectbox div[data-baseweb="select"], 
.stNumberInput div[data-baseweb="input"] {
    background: var(--bg-input) !important;
    border: 2px solid var(--border-color) !important;
    border-radius: 14px !important;
    min-height: 54px !important;
    box-shadow: inset 0 4px 8px rgba(0,0,0,0.4);
    transition: border-color 0.3s ease, box-shadow 0.3s ease !important;
}

.stSelectbox div[data-baseweb="select"]:hover,
.stNumberInput div[data-baseweb="input"]:hover {
    border-color: var(--neon-dim) !important;
    box-shadow: inset 0 4px 8px rgba(0,0,0,0.4), 0 0 15px var(--neon-glow) !important;
}

.stSelectbox div[data-baseweb="select"]:focus-within,
.stNumberInput div[data-baseweb="input"]:focus-within {
    border-color: var(--neon) !important;
    box-shadow: inset 0 4px 8px rgba(0,0,0,0.4), 0 0 25px var(--neon-glow-strong) !important;
}

/* ── FIX: REMOVE INNER DOUBLE BORDERS ── */
.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput div[data-baseweb="input"] > div {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}

.stSelectbox div[data-baseweb="select"] > div > div,
.stNumberInput input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    font-size: 16px !important;
}

.stNumberInput input {
    text-align: center;
}

.stNumberInput div[data-baseweb="input"] button {
    background: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    color: var(--neon) !important;
}
.stNumberInput div[data-baseweb="input"] button:hover {
    background: rgba(0, 212, 255, 0.1) !important;
}
.stNumberInput div[data-baseweb="input"] button svg {
    fill: var(--neon) !important;
}

/* ── DROPDOWN LIST ── */
div[data-baseweb="popover"] {
    background: #0a0f1e !important;
    border: 1.5px solid var(--neon) !important;
    border-radius: 16px !important;
    box-shadow: 0 15px 50px rgba(0,0,0,0.9), 0 0 30px var(--neon-glow) !important;
    overflow: hidden;
}

div[data-baseweb="popover"] ul {
    padding: 10px !important;
    background: transparent !important;
}

div[data-baseweb="popover"] li {
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 14px 20px !important;
    border-radius: 10px !important;
    margin-bottom: 4px !important;
    transition: all 0.2s ease !important;
    background: transparent !important;
}

div[data-baseweb="popover"] li:hover,
div[data-baseweb="popover"] li[data-highlighted="true"] {
    background: rgba(0, 212, 255, 0.1) !important;
    color: var(--neon) !important;
    text-shadow: 0 0 8px var(--neon-glow);
}

.stSelectbox div[data-baseweb="select"] svg {
    fill: var(--neon) !important;
    width: 28px !important;
    height: 28px !important;
    filter: drop-shadow(0 0 4px var(--neon-glow));
}

.stRadio div[role="radiogroup"] {
    gap: 16px !important;
    background: var(--bg-input);
    border: 2px solid var(--border-color);
    border-radius: 14px;
    padding: 10px !important;
    box-shadow: inset 0 4px 8px rgba(0,0,0,0.4);
}

.stRadio div[role="radiogroup"] label {
    background: transparent !important;
    border: 2px solid transparent !important;
    border-radius: 10px !important;
    padding: 10px 24px !important;
    color: var(--text-secondary) !important;
    font-weight: 700 !important;
}

.stRadio div[role="radiogroup"] label:hover {
    color: var(--text-primary) !important;
}

.stRadio div[role="radiogroup"] label[data-checked="true"] {
    border-color: var(--neon) !important;
    background: rgba(0, 212, 255, 0.1) !important;
    color: var(--neon) !important;
    box-shadow: 0 0 20px var(--neon-glow);
}

/* ── MAIN BUTTON ── */
div.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, var(--neon) 0%, var(--neon-dim) 100%) !important;
    color: #000000 !important;
    font-size: 24px !important;
    font-weight: 900 !important;
    letter-spacing: 3px;
    border-radius: 18px !important;
    padding: 24px 24px !important;
    border: none !important;
    box-shadow: 0 0 30px var(--neon-glow), 0 10px 30px rgba(0, 0, 0, 0.6) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    text-transform: uppercase;
    position: relative;
    overflow: hidden;
    animation: btnPulse 3s infinite;
}

@keyframes btnPulse {
    0% { box-shadow: 0 0 20px var(--neon-glow), 0 10px 30px rgba(0, 0, 0, 0.6); }
    50% { box-shadow: 0 0 40px var(--neon-glow-strong), 0 10px 30px rgba(0, 0, 0, 0.6); }
    100% { box-shadow: 0 0 20px var(--neon-glow), 0 10px 30px rgba(0, 0, 0, 0.6); }
}

div.stButton > button:hover {
    background: linear-gradient(135deg, #33ddff 0%, var(--neon) 100%) !important;
    transform: translateY(-5px) scale(1.02);
    animation: none;
    box-shadow: 0 0 60px var(--neon-glow-strong), 0 15px 40px rgba(0, 0, 0, 0.7) !important;
}

/* ── RESULT ANIMATIONS ── */
.result-panel {
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.05), rgba(15, 23, 42, 0.8));
    backdrop-filter: blur(20px);
    border: 2px solid var(--neon);
    border-radius: 28px;
    padding: 48px;
    margin-top: 30px;
    box-shadow: 0 0 80px var(--neon-glow);
    position: relative;
    overflow: hidden;
    animation: slideUp 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}

@keyframes slideUp {
    from { transform: translateY(60px); opacity: 0; }
    to { transform: translateY(0); opacity: 1; }
}

.moving-taxi {
    font-size: 64px;
    position: relative;
    display: inline-block;
    animation: driveIn 1.2s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    text-shadow: 0 0 30px var(--neon-glow-strong);
}

@keyframes driveIn {
    0% { transform: translateX(-100vw) rotate(-5deg); opacity: 0; }
    60% { transform: translateX(10px) rotate(2deg); opacity: 1; }
    80% { transform: translateX(-5px) rotate(-1deg); }
    100% { transform: translateX(0) rotate(0deg); opacity: 1; }
}

.price-reveal {
    animation: pricePop 0.6s cubic-bezier(0.16, 1, 0.3, 1) 0.4s both;
}

@keyframes pricePop {
    0% { transform: scale(0.5); opacity: 0; text-shadow: 0 0 0 transparent; }
    60% { transform: scale(1.1); }
    100% { transform: scale(1); opacity: 1; text-shadow: 0 0 40px var(--neon-glow-strong); }
}

/* ── METRICS ── */
[data-testid="stMetricValue"] {
    font-size: 48px !important;
    font-weight: 900 !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stMetricLabel"] {
    font-size: 12px !important;
    font-weight: 800 !important;
    color: var(--text-secondary) !important;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.stMetric {
    background: rgba(0, 0, 0, 0.4) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 18px !important;
    padding: 28px !important;
    text-align: center;
}

.total-metric [data-testid="stMetricValue"] {
    color: var(--neon) !important;
    font-size: 64px !important;
}

/* ── BREAKDOWN ── */
.breakdown-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 0;
    border-bottom: 1px solid rgba(30, 41, 59, 0.4);
}
.breakdown-label { color: var(--text-secondary); font-weight: 600; font-size: 16px; }
.breakdown-value { color: var(--text-primary); font-weight: 700; font-size: 18px; }

.breakdown-total {
    display: flex; justify-content: space-between; align-items: center;
    padding: 28px 0 0 0; margin-top: 20px; border-top: 2px solid var(--neon);
}
.breakdown-total .breakdown-label { color: var(--neon); font-weight: 800; font-size: 20px; }
.breakdown-total .breakdown-value { color: var(--neon); font-weight: 900; font-size: 32px; text-shadow: 0 0 25px var(--neon-glow); }

.hero-title {
    text-align: center; font-size: 64px; font-weight: 900;
    background: linear-gradient(135deg, #ffffff 0%, var(--neon) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 8px; letter-spacing: -3px;
    filter: drop-shadow(0 0 30px var(--neon-glow));
}
.hero-sub {
    text-align: center; color: var(--text-muted); font-size: 14px; font-weight: 700;
    margin-bottom: 50px; letter-spacing: 6px; text-transform: uppercase;
}

.stSuccess { background: rgba(0, 230, 118, 0.05) !important; border: 1px solid rgba(0, 230, 118, 0.4) !important; border-radius: 14px !important; }
.stSuccess p { color: var(--success) !important; font-weight: 700 !important; }
.stWarning { background: rgba(255, 171, 0, 0.05) !important; border: 1px solid rgba(255, 171, 0, 0.4) !important; border-radius: 14px !important; }
.stWarning p { color: var(--warning) !important; font-weight: 700 !important; }
.stInfo { background: rgba(0, 212, 255, 0.05) !important; border: 1px solid rgba(0, 212, 255, 0.4) !important; border-radius: 14px !important; }
.stInfo p { color: var(--neon) !important; font-weight: 500 !important; }

.footer { text-align: center; padding: 40px 0 20px 0; color: var(--text-muted); font-size: 11px; letter-spacing: 3px; text-transform: uppercase; border-top: 1px solid var(--border-color); margin-top: 60px; }
.footer span { color: var(--neon); font-weight: 700; }

.route-box {
    background: linear-gradient(135deg, rgba(0,0,0,0.5), rgba(6, 10, 20, 0.8));
    border: 1.5px solid var(--border-neon); border-radius: 16px; padding: 24px;
    margin-top: 10px; text-align: center; box-shadow: 0 0 20px var(--neon-glow);
}
.status-badge {
    padding: 14px 20px; border-radius: 12px; font-weight: 800; font-size: 13px;
    text-align: center; letter-spacing: 1px; margin-bottom: 12px;
    display: flex; align-items: center; justify-content: center; gap: 10px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────
# HEADER
# ─────────────────────────────
st.markdown('<div class="hero-title">NYC TAXI FARE</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Machine Learning Prediction Engine</div>', unsafe_allow_html=True)


# ─────────────────────────────
# ROW 1: TRIP DETAILS
# ─────────────────────────────
st.markdown("""
<div class="panel">
    <div class="section-header"><span>📌</span> Trip Details</div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3, gap="large")

with c1:
    distance_km = st.number_input("Distance (KM)", min_value=0.1, max_value=100.0, value=5.0, step=0.1, key="distance")
    passenger_count = st.selectbox("Passengers", [1, 2, 3, 4, 5, 6], index=0, key="passengers")

with c2:
    # 12-Hour AM/PM Format
    hours_12h = [f"{h % 12 if h % 12 != 0 else 12}:00 {'AM' if h < 12 else 'PM'}" for h in range(24)]
    selected_hour_str = st.selectbox("Pickup Time", hours_12h, index=9, key="hour")
    hour = hours_12h.index(selected_hour_str) # Convert back to 0-23 for ML model
    
    day_name = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], key="day")

with c3:
    payment = st.radio("Payment Type", ["Card", "Cash"], horizontal=True, key="payment")


# ─────────────────────────────
# ROW 2: LOCATIONS
# ─────────────────────────────
st.markdown("""
<div class="panel" style='margin-top: -10px;'>
    <div class="section-header"><span>📍</span> Locations</div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1, 1, 1.5], gap="large")

location_options = ["Normal", "Manhattan", "JFK", "LGA", "EWR"]

with c1:
    pickup_type = st.selectbox("Pickup Zone", location_options, key="pickup_location")

with c2:
    dropoff_type = st.selectbox("Dropoff Zone", location_options, index=1, key="dropoff_location")

with c3:
    # Route Visualizer
    st.markdown(f"""
    <div class="route-box">
        <div style="color: var(--text-muted); font-size: 10px; font-weight: 800; letter-spacing: 3px; margin-bottom: 8px; text-transform: uppercase;">Active Route</div>
        <div style="font-size: 24px; font-weight: 900; color: var(--neon); text-shadow: 0 0 10px var(--neon-glow-strong); position: relative; z-index: 2;">
            {pickup_type} ➜ {dropoff_type}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────
# ROW 3: ADVANCED
# ─────────────────────────────
st.markdown("""
<div class="panel" style='margin-top: -10px;'>
    <div class="section-header"><span>⚙️</span> Advanced Config</div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3, gap="large")

with c1:
    vendor = st.selectbox("Vendor", ["Creative Mobile Technologies (CMT)", "VeriFone Inc. (VTS)"], key="vendor")

with c2:
    rate = st.selectbox("Rate Code", ["Standard", "JFK Flat", "Newark", "Nassau", "Negotiated"], key="ratecode")

with c3:
    is_rush = hour in [16, 17, 18, 19]
    is_night_val = (hour >= 20 or hour <= 6)
    
    if is_rush:
        st.markdown('<div class="status-badge" style="background: rgba(255, 171, 0, 0.1); border: 1px solid rgba(255, 171, 0, 0.4); color: #ffab00; box-shadow: 0 0 15px rgba(255,171,0,0.2);">⚡ RUSH HOUR ACTIVE</div>', unsafe_allow_html=True)
    elif is_night_val:
        st.markdown('<div class="status-badge" style="background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(99, 102, 241, 0.4); color: #818cf8; box-shadow: 0 0 15px rgba(99,102,241,0.2);">🌙 NIGHT SURCHARGE ACTIVE</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge" style="background: rgba(0, 230, 118, 0.1); border: 1px solid rgba(0, 230, 118, 0.4); color: #00e676; box-shadow: 0 0 15px rgba(0,230,118,0.2);">✅ STANDARD PRICING</div>', unsafe_allow_html=True)


# ─────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────
day = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(day_name)

is_card = int(payment == "Card")
is_rush_hour = int(hour in [16, 17, 18, 19])
is_night = int(hour >= 20 or hour <= 6)
is_weekday = int(day < 5)

pickup_manhattan = int(pickup_type == "Manhattan")
dropoff_manhattan = int(dropoff_type == "Manhattan")
pickup_jfk = int(pickup_type == "JFK")
dropoff_jfk = int(dropoff_type == "JFK")
pickup_lga = int(pickup_type == "LGA")
dropoff_lga = int(dropoff_type == "LGA")
pickup_ewr = int(pickup_type == "EWR")
dropoff_ewr = int(dropoff_type == "EWR")

# Updated Vendor Logic
VendorID_2 = int(vendor == "VeriFone Inc. (VTS)")

RATE_MAP = {
    "Standard": (0, 0, 0, 0),
    "JFK Flat": (1, 0, 0, 0),
    "Newark":   (0, 1, 0, 0),
    "Nassau":   (0, 0, 1, 0),
    "Negotiated": (0, 0, 0, 1),
}
RateCodeID_2, RateCodeID_3, RateCodeID_4, RateCodeID_5 = RATE_MAP[rate]

jfk_flat_fare_trip = int((pickup_jfk and dropoff_manhattan) or (pickup_manhattan and dropoff_jfk))

# Validation
if distance_km > 35 and pickup_manhattan and dropoff_manhattan:
    st.warning("⚠️ Distance unusually high for Manhattan-only trip.")
if (pickup_ewr or dropoff_ewr) and rate != "Newark":
    st.warning("💡 EWR trips typically use Newark rate code.")
if jfk_flat_fare_trip and rate != "JFK Flat":
    st.warning("💡 JFK ↔ Manhattan trips typically use JFK Flat rate.")


# ─────────────────────────────
# PREDICT BUTTON
# ─────────────────────────────
st.markdown("<div style='padding: 10px 0;'></div>", unsafe_allow_html=True)
predict_clicked = st.button("🚕  CALCULATE ESTIMATED FARE  🚕", key="predict_button")


# ─────────────────────────────
# PREDICTION LOGIC
# ─────────────────────────────
if predict_clicked:

    # Animation: Simulate calculation
    with st.spinner('🚕 Calculating best route...'):
        time.sleep(1.2)

    input_data = {
        'passenger_count': passenger_count, 'is_card': is_card, 'distance_km': distance_km,
        'hour': hour, 'day': day, 'pickup_jfk': pickup_jfk, 'dropoff_jfk': dropoff_jfk,
        'pickup_lga': pickup_lga, 'dropoff_lga': dropoff_lga, 'pickup_ewr': pickup_ewr,
        'dropoff_ewr': dropoff_ewr, 'is_rush_hour': is_rush_hour, 'is_night': is_night,
        'VendorID_2': VendorID_2, 'RateCodeID_2': RateCodeID_2, 'RateCodeID_3': RateCodeID_3,
        'RateCodeID_4': RateCodeID_4, 'RateCodeID_5': RateCodeID_5,
        'pickup_manhattan': pickup_manhattan, 'dropoff_manhattan': dropoff_manhattan,
        'jfk_flat_fare_trip': jfk_flat_fare_trip
    }

    X = pd.DataFrame([input_data])[FEATURE_COLUMNS]
    base_fare = float(model.predict(X)[0])

    base_fare = max(base_fare, 3.0)
    base_fare = min(base_fare, 300.0)

    if jfk_flat_fare_trip:
        base_fare = 70.0

    # ── PRICING ENGINE ──
    extra = 0.0
    if is_night: extra += 1.0
    if is_rush_hour and is_weekday: extra += 2.5

    mta_tax = 0.50
    improvement_fee = 1.00
    congestion = 2.50 if dropoff_manhattan else 0.0
    airport_fee = 1.75 if (pickup_jfk or pickup_lga) else 0.0
    estimated_tolls = 7.50 if (pickup_jfk or dropoff_jfk) else 0.0
    
    if pickup_ewr or dropoff_ewr:
        estimated_tolls = max(estimated_tolls, 10.0)

    total = (
        base_fare + extra + mta_tax +
        improvement_fee + congestion +
        airport_fee + estimated_tolls
    )

    # ── OUTPUT UI WITH ANIMATION ──
    st.markdown("""
    <div class="result-panel">
        <div style="text-align: center; margin-bottom: 20px;">
            <span class="moving-taxi">🚕</span>
        </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("BASE FARE", f"${base_fare:.2f}")
    with m2:
        st.metric("SURCHARGES", f"${extra + congestion + airport_fee + estimated_tolls:.2f}")
    with m3:
        st.markdown('<div class="total-metric price-reveal">', unsafe_allow_html=True)
        st.metric("ESTIMATED TOTAL", f"${total:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # ── BREAKDOWN ──
    st.markdown("<div style='margin-top: 40px;'></div>", unsafe_allow_html=True)
    
    b1, b2 = st.columns([2, 1])
    
    with b1:
        st.markdown("""
        <div class="panel">
            <div class="section-header"><span>📊</span> Detailed Breakdown</div>
        """, unsafe_allow_html=True)
        
        items = [
            ("🚕  Base Meter Fare", base_fare),
            ("🌙  Night Surcharge", 1.0 if is_night else 0.0),
            ("🚗  Rush Hour Surcharge", 2.5 if (is_rush_hour and is_weekday) else 0.0),
            ("🏙️  Congestion Surcharge", congestion),
            ("🏛️  MTA Tax", mta_tax),
            ("🔧  Improvement Fee", improvement_fee),
            ("✈️  Airport Fee", airport_fee),
            ("🛣️  Estimated Tolls", estimated_tolls),
        ]

        for label, value in items:
            if value > 0:
                st.markdown(
                    f'<div class="breakdown-row"><span class="breakdown-label">{label}</span><span class="breakdown-value">+ ${value:.2f}</span></div>', 
                    unsafe_allow_html=True
                )

        st.markdown(
            f'<div class="breakdown-total"><span class="breakdown-label">💰 Estimated Total</span><span class="breakdown-value">${total:.2f}</span></div>', 
            unsafe_allow_html=True
        )
        
        if jfk_flat_fare_trip:
            st.warning("✈️ JFK Flat Fare Rule Applied ($70 Base)")
            
        st.markdown('</div>', unsafe_allow_html=True)

    with b2:
        st.markdown("""
        <div class="panel">
            <div class="section-header"><span>💡</span> Trip Info</div>
            <div style="color: var(--text-secondary); font-size: 15px; line-height: 2;">
                <p><b style="color:var(--neon)">Distance:</b> {dist} km</p>
                <p><b style="color:var(--neon)">Route:</b> {pu} → {do}</p>
                <p><b style="color:var(--neon)">Time:</b> {hr}</p>
                <p><b style="color:var(--neon)">Payment:</b> {pay}</p>
                <p style="margin-top: 24px; font-size: 12px; color: var(--text-muted); border-top: 1px solid var(--border-color); padding-top: 16px;">* Tip is NOT included. Standard tip is 15-20%.</p>
            </div>
        </div>
        """.format(dist=distance_km, pu=pickup_type, do=dropoff_type, hr=selected_hour_str, pay=payment), unsafe_allow_html=True)


# ─────────────────────────────
# REFERENCE & FOOTER
# ─────────────────────────────
with st.expander("📋 NYC Taxi Rate & Surcharge Reference"):
    st.markdown("""
    - **Night Surcharge**: $1.00 (8 PM – 6 AM)
    - **Rush Hour Surcharge**: $2.50 (4 PM – 8 PM Weekdays)
    - **Congestion Surcharge**: $2.50 (Manhattan dropoff 96th St & below)
    - **MTA Tax**: $0.50 (All trips)
    - **Improvement Fee**: $1.00 (All trips)
    - **Airport Fee**: $1.75 (JFK/LGA pickups)
    - **JFK Flat Fare**: $70.00 (JFK ↔ Manhattan)
    - **Newark Tolls**: ~$10.00 estimated
    """)

st.markdown("""
<div class="footer">
    Powered by <span>XGBoost</span> &middot; NYC TLC Open Data &middot; Built with <span>Streamlit</span>
</div>
""", unsafe_allow_html=True)
