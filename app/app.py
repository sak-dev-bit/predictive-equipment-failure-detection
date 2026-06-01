import streamlit as st
import pandas as pd
import os
import sys

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from database import DatabaseManager

st.set_page_config(
    page_title="Eaton Power Management | Predictive Maintenance",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark mode and premium Eaton styling
st.markdown("""
    <style>
        .stApp {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        h1, h2, h3 {
            color: #00BFFF; /* Eaton blue accent */
        }
        .metric-card {
            background-color: #1E2530;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
            text-align: center;
        }
        .stImage > img {
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.5);
        }
    </style>
""", unsafe_allow_html=True)

st.title("⚡ Eaton Predictive Maintenance Dashboard")
st.markdown("Monitor UPS Modules and Power Distribution Units for impending failures.")

@st.cache_resource
def get_db():
    # Will create a file inference.db if it doesn't exist
    return DatabaseManager(db_path=os.path.join(os.path.dirname(__file__), '..', 'inference.db'))

db = get_db()

# Insert dummy data if empty so the UI looks good initially
if len(db.fetch_all()) == 0:
    import datetime
    ts = datetime.datetime.now().isoformat()
    db.insert_log(101, 1, 150.0, 0.05, ts)
    db.insert_log(102, 1, 40.0, 0.45, ts)
    db.insert_log(103, 1, 8.0, 0.92, ts) # Critical
    db.insert_log(104, 1, 12.0, 0.81, ts) # High Risk

col1, col2, col3 = st.columns(3)

with col1:
    failing = db.get_failing_engines(threshold=15)
    st.markdown(f'<div class="metric-card"><h3>Critical UPS Modules</h3><h1>{len(failing)}</h1><p>RUL ≤ 15 Cycles</p></div>', unsafe_allow_html=True)

with col2:
    high_risk = db.get_high_risk_engines(threshold=0.8)
    st.markdown(f'<div class="metric-card"><h3>High-Risk Units</h3><h1>{len(high_risk)}</h1><p>Failure Prob > 80%</p></div>', unsafe_allow_html=True)

with col3:
    avg_rul = db.get_average_rul()
    overall_avg = sum(avg_rul.values()) / len(avg_rul) if avg_rul else 0
    st.markdown(f'<div class="metric-card"><h3>Fleet Avg RUL</h3><h1>{overall_avg:.1f}</h1><p>Cycles Remaining</p></div>', unsafe_allow_html=True)


st.divider()

st.subheader("Model Explainability (SHAP)")
reports_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'reports'))
shap_path = os.path.join(reports_dir, 'shap_importance.png')

if os.path.exists(shap_path):
    st.image(shap_path, caption="SHAP Feature Importance for Power Metrics", use_container_width=True)
else:
    st.info(f"SHAP plot not found at {shap_path}. Please run the evaluation pipeline.")

st.divider()
st.subheader("Performance Metrics")
col_plot1, col_plot2 = st.columns(2)

rmse_path = os.path.join(reports_dir, 'rmse_plot.png')
r2_path = os.path.join(reports_dir, 'r2_plot.png')

with col_plot1:
    if os.path.exists(rmse_path):
        st.image(rmse_path, caption="Residuals (RMSE)", use_container_width=True)
    else:
        st.warning(f"RMSE plot not found at {rmse_path}")
with col_plot2:
    if os.path.exists(r2_path):
        st.image(r2_path, caption="Actual vs Predicted (R²)", use_container_width=True)
    else:
        st.warning(f"R² plot not found at {r2_path}")
