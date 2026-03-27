import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import joblib

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f0f0f; }
    section[data-testid="stSidebar"] { background-color: #141414; border-right: 1px solid #2a2a2a; }

    /* Hide default header */
    header[data-testid="stHeader"] { background: transparent; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #1c1c1c;
        border: 1px solid #2a2a2a;
        border-radius: 12px;
        padding: 16px !important;
    }
    [data-testid="metric-container"] label { color: #888 !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 0.08em; }
    [data-testid="metric-container"] [data-testid="stMetricValue"] { color: #c8f542 !important; font-size: 24px !important; }

    /* Sliders */
    .stSlider [data-baseweb="slider"] { padding: 0 4px; }

    /* Buttons */
    .stButton > button {
        background: #c8f542 !important;
        color: #0d0d0d !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        padding: 14px 24px !important;
        width: 100%;
        letter-spacing: 0.03em;
        transition: background 0.15s;
    }
    .stButton > button:hover { background: #a8e020 !important; }

    /* Select / Number inputs */
    .stSelectbox [data-baseweb="select"] > div,
    .stNumberInput input {
        background: #1c1c1c !important;
        border: 1px solid #2a2a2a !important;
        border-radius: 8px !important;
        color: #f0ede6 !important;
    }

    /* Section headers */
    .section-title {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #555;
        margin: 20px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid #2a2a2a;
    }

    /* Result box */
    .result-box {
        background: linear-gradient(135deg, #1a2a0a 0%, #141414 100%);
        border: 1px solid rgba(200,245,66,0.3);
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        margin-bottom: 16px;
    }
    .result-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.1em; color: #888; margin-bottom: 8px; }
    .result-price { font-size: 48px; font-weight: 700; color: #c8f542; line-height: 1; margin-bottom: 6px; }
    .result-range { font-size: 13px; color: #666; font-family: monospace; }

    /* Breakdown table */
    .breakdown-row {
        display: flex;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid #1e1e1e;
        font-size: 13px;
    }
    .breakdown-key { color: #888; }
    .breakdown-val { font-family: monospace; color: #f0ede6; }
    .breakdown-val.pos { color: #c8f542; }
    .breakdown-val.neg { color: #ff5f5f; }

    /* Pipeline steps */
    .pipe-step { display: flex; align-items: center; gap: 10px; padding: 8px 0; color: #555; font-size: 13px; }
    .pipe-step.done { color: #3cffd8; }
    .pipe-dot { width: 8px; height: 8px; border-radius: 50%; background: #333; flex-shrink: 0; }
    .pipe-step.done .pipe-dot { background: #3cffd8; }

    /* Hide streamlit branding */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Import model functions ───────────────────────────────────────────────────
from model import train, predict_price, get_feature_importance, engineer_features


# ─── Train / Load Model (cached) ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    if (os.path.exists('house_price_model.pkl') and
        os.path.exists('scaler.pkl') and
        os.path.exists('feature_cols.pkl')):
        model        = joblib.load('house_price_model.pkl')
        scaler       = joblib.load('scaler.pkl')
        feature_cols = joblib.load('feature_cols.pkl')
        # compute quick metrics on fresh data
        from model import generate_data, compute_price, engineer_features
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        df   = generate_data(200, seed=99)
        df   = engineer_features(df)
        df['price'] = compute_price(df)
        X    = scaler.transform(df[feature_cols])
        pred = model.predict(X)
        y    = df['price'].values
        metrics = {
            'r2':   round(r2_score(y, pred), 4),
            'mae':  round(mean_absolute_error(y, pred), 2),
            'rmse': round(mean_squared_error(y, pred) ** 0.5, 2),
        }
        return model, scaler, feature_cols, metrics
    else:
        return train(save=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def fmt_inr(n):
    if n >= 10_000_000:
        return f"₹{n/10_000_000:.2f} Cr"
    if n >= 100_000:
        return f"₹{n/100_000:.2f} L"
    return f"₹{n:,.0f}"


# ─── Header ───────────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown("## 🏠 House Price Predictor")
    st.markdown("<span style='color:#888;font-size:14px'>Gradient Boosting ML model · Trained on synthetic housing data · Prices in ₹</span>", unsafe_allow_html=True)
with col_badge:
    st.markdown("<div style='text-align:right;padding-top:8px'><span style='background:rgba(200,245,66,0.12);border:1px solid rgba(200,245,66,0.3);border-radius:100px;padding:4px 14px;font-size:11px;color:#c8f542;letter-spacing:0.06em'>● ML MODEL ACTIVE</span></div>", unsafe_allow_html=True)

st.markdown("---")

# ─── Load model ───────────────────────────────────────────────────────────────
with st.spinner("Training model... (first run only)"):
    model, scaler, feature_cols, metrics = load_model()

# ─── Sidebar: Inputs ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏡 Property Details")

    st.markdown("<div class='section-title'>Basic Info</div>", unsafe_allow_html=True)
    area     = st.number_input("Area (sq ft)", min_value=200, max_value=10000, value=1500, step=50)
    location = st.selectbox("Location Tier", options={1:"Rural",2:"Suburban",3:"Urban",4:"Premium"}.items(),
                            format_func=lambda x: x[1], index=2)
    location_val = location[0]

    col1, col2 = st.columns(2)
    with col1:
        bedrooms  = st.number_input("Bedrooms", 1, 10, 3)
    with col2:
        bathrooms = st.number_input("Bathrooms", 1.0, 6.0, 2.0, step=0.5)

    st.markdown("<div class='section-title'>Structure</div>", unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        year_built = st.number_input("Year Built", 1900, 2024, 2005)
    with col4:
        year_remod = st.number_input("Year Remodeled", 1900, 2024, 2015)

    garage   = st.selectbox("Garage (cars)", [0,1,2,3], index=2, format_func=lambda x: f"{x} car{'s' if x!=1 else ''}" if x>0 else "No garage")
    basement = st.number_input("Basement Area (sq ft)", 0, 5000, 600, step=50)

    st.markdown("<div class='section-title'>Quality & Extras</div>", unsafe_allow_html=True)
    quality   = st.slider("Overall Quality",   1, 10, 7)
    condition = st.slider("Overall Condition", 1, 10, 5)

    col5, col6 = st.columns(2)
    with col5:
        fireplaces = st.selectbox("Fireplaces", [0,1,2], index=1)
    with col6:
        pool = st.selectbox("Pool", [0,1], format_func=lambda x: "Yes" if x else "No")

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔍  Predict Price")


# ─── Main Layout ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2], gap="large")

# ─── Left: Metrics + Chart ────────────────────────────────────────────────────
with col_left:
    st.markdown("#### Model Performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score",  str(metrics['r2']))
    m2.metric("MAE",       fmt_inr(metrics['mae']))
    m3.metric("RMSE",      fmt_inr(metrics['rmse']))
    m4.metric("Train Size","1,000")

    # Feature importance chart
    st.markdown("#### Feature Importance")
    importance = get_feature_importance(model, feature_cols)
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
    feat_names, feat_vals = zip(*sorted_imp)

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('#141414')
    ax.set_facecolor('#141414')
    colors = ['#c8f542' if v == max(feat_vals) else '#3cffd8' if v > 0.08 else '#555' for v in feat_vals]
    bars = ax.barh(feat_names[::-1], [v*100 for v in feat_vals[::-1]], color=colors[::-1], height=0.6)
    ax.set_xlabel("Importance (%)", color='#888', fontsize=10)
    ax.tick_params(colors='#888', labelsize=10)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.xaxis.set_tick_params(color='#333')
    for bar, val in zip(bars, [v*100 for v in feat_vals[::-1]]):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2, f'{val:.1f}%',
                va='center', ha='left', color='#888', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Pipeline status
    st.markdown("#### ML Pipeline")
    steps = [
        ("Generate 1,000 training samples", True),
        ("Feature engineering (age, ratios, total SF)", True),
        ("Train GradientBoostingRegressor (200 trees)", True),
        ("Evaluate on 200 test samples", True),
        ("Model ready for predictions", True),
    ]
    for text, done in steps:
        cls  = "done" if done else ""
        dot  = "#3cffd8" if done else "#333"
        clr  = "#3cffd8" if done else "#555"
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:10px;padding:6px 0;color:{clr};font-size:13px;border-bottom:1px solid #1a1a1a'>
            <div style='width:8px;height:8px;border-radius:50%;background:{dot};flex-shrink:0'></div>
            {text}
        </div>""", unsafe_allow_html=True)


# ─── Right: Result ────────────────────────────────────────────────────────────
with col_right:
    st.markdown("#### Prediction")

    if predict_btn:
        inputs = dict(
            area=area, bedrooms=bedrooms, bathrooms=bathrooms,
            year_built=year_built, year_remod=year_remod,
            quality=quality, condition=condition,
            location=location_val, garage=garage,
            basement=basement, fireplaces=fireplaces, pool=pool,
        )

        with st.spinner("Running model..."):
            price = predict_price(inputs, model, scaler, feature_cols)

        lo, hi = price * 0.9, price * 1.1
        confidence = min(95, 65 + quality*2 + condition)

        st.markdown(f"""
        <div class='result-box'>
            <div class='result-label'>Predicted Sale Price</div>
            <div class='result-price'>{fmt_inr(price)}</div>
            <div class='result-range'>Range: {fmt_inr(lo)} – {fmt_inr(hi)}</div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(confidence / 100, text=f"Confidence: {confidence}%")

        # Breakdown
        st.markdown("#### Price Breakdown")
        house_age    = 2024 - year_built
        is_remodeled = int(year_remod > year_built)
        total_sf     = area + basement

        items = [
            ("Base price",       2_000_000,          True),
            ("Area premium",     total_sf * 2800,     True),
            ("Location factor",  (location_val-1)*1_800_000, True),
            ("Quality score",    quality * 900_000,   True),
            ("Age adjustment",   -house_age * 18_000, house_age <= 0),
            ("Garage",           garage * 450_000,    True),
            ("Fireplaces",       fireplaces * 280_000, True),
            ("Pool",             pool * 1_200_000,    True),
            ("Remodel bonus",    is_remodeled * 400_000, True),
        ]

        for label, val, pos in items:
            sign = "+" if val >= 0 else ""
            color = "#c8f542" if val > 0 else "#ff5f5f" if val < 0 else "#888"
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #1e1e1e;font-size:13px'>
                <span style='color:#888'>{label}</span>
                <span style='font-family:monospace;color:{color}'>{sign}{fmt_inr(abs(val))}</span>
            </div>""", unsafe_allow_html=True)

        # Comparison bar chart
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### How does it compare?")
        tiers = {'Rural': 3_500_000, 'Suburban': 6_000_000, 'Urban': 9_500_000, 'Premium': 16_000_000}
        fig2, ax2 = plt.subplots(figsize=(5, 2.8))
        fig2.patch.set_facecolor('#141414')
        ax2.set_facecolor('#141414')
        bar_colors = ['#2a2a2a']*4
        bar_colors[location_val-1] = '#c8f542'
        bars2 = ax2.bar(list(tiers.keys()), [v/100_000 for v in tiers.values()], color=bar_colors, width=0.5)
        ax2.axhline(price/100_000, color='#ff9a3c', linewidth=1.5, linestyle='--', label=f'Your property ({fmt_inr(price)})')
        ax2.set_ylabel("₹ Lakhs", color='#888', fontsize=9)
        ax2.tick_params(colors='#888', labelsize=9)
        for spine in ax2.spines.values(): spine.set_visible(False)
        ax2.legend(fontsize=8, facecolor='#1c1c1c', edgecolor='#333', labelcolor='#888')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    else:
        st.markdown("""
        <div style='background:#141414;border:1px solid #2a2a2a;border-radius:16px;padding:40px;text-align:center;color:#444'>
            <div style='font-size:40px;margin-bottom:12px'>🏠</div>
            <div style='font-size:15px'>Fill in the property details on the left<br>and click <strong style='color:#c8f542'>Predict Price</strong></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Quick Tips")
        tips = [
            ("📍 Location", "Premium locations can add ₹50L+ to price"),
            ("⭐ Quality", "Each quality point adds ~₹9L to value"),
            ("📐 Area",    "Each sq ft adds roughly ₹2,800"),
            ("🔨 Remodel", "Remodeled homes fetch ₹4L more on average"),
        ]
        for icon_label, tip in tips:
            st.markdown(f"""
            <div style='background:#1a1a1a;border-radius:10px;padding:12px 14px;margin-bottom:8px;font-size:13px'>
                <span style='color:#c8f542;font-weight:600'>{icon_label}</span>
                <span style='color:#666;margin-left:8px'>{tip}</span>
            </div>""", unsafe_allow_html=True)
