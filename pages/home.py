import json
from pathlib import Path
import plotly.express as px
import pandas as pd
import streamlit as st

from src.preprocessing import clean_dataset, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Traffic.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "generated_reports" / "metrics.json"


def render_home_page() -> None:
    df = clean_dataset(load_dataset(DATA_PATH))

    # Hero / Title Section
    st.markdown(
        """
        <div class='card' style='background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%); color: white; border: none; padding: 2.25rem 2rem;'>
            <div style='display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;'>
                <div>
                    <h1 style='margin:0 0 0.5rem 0; font-size: 2.3rem; font-weight: 800; letter-spacing: -0.03em;'>AI-Powered Smart Traffic Congestion Prediction System</h1>
                    <p style='margin:0; font-size:1.1rem; opacity:0.95; font-weight: 500;'>A professional real-time traffic analysis and machine learning congestion forecasting dashboard.</p>
                </div>
                <div style='font-size:3.8rem;'>🚦</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load metrics.json
    metrics = {}
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as handle:
                metrics = json.load(handle)
        except Exception:
            pass

    # 4 KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>Total Dataset Records</div>
                <div style='font-size:1.85rem; font-weight:800; color:#0f172a; margin-top:0.25rem;'>{df.shape[0]:,}</div>
                <div style='font-size:0.75rem; color:#10b981; font-weight:600; margin-top:0.15rem;'>📊 100% Loaded</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col2:
        acc = metrics.get("accuracy", 0.0) * 100
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>Model Accuracy</div>
                <div style='font-size:1.85rem; font-weight:800; color:#2563eb; margin-top:0.25rem;'>{acc:.2f}%</div>
                <div style='font-size:0.75rem; color:#2563eb; font-weight:600; margin-top:0.15rem;'>🎯 High Performance</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>Traffic Classes</div>
                <div style='font-size:1.85rem; font-weight:800; color:#0f766e; margin-top:0.25rem;'>{len(df["Traffic Situation"].unique())}</div>
                <div style='font-size:0.75rem; color:#0f766e; font-weight:600; margin-top:0.15rem;'>🚦 Low, Normal, Heavy, High</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col4:
        best_model_name = metrics.get("best_model", "Random Forest")
        # Format model name nicely
        if best_model_name == "RandomForest":
            best_model_name = "Random Forest"
        elif best_model_name == "DecisionTree":
            best_model_name = "Decision Tree"
            
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>Best Model</div>
                <div style='font-size:1.6rem; font-weight:800; color:#b45309; margin-top:0.45rem;'>{best_model_name}</div>
                <div style='font-size:0.75rem; color:#b45309; font-weight:600; margin-top:0.15rem;'>🤖 Classifier Selected</div>
            </div>
            """, 
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📊 Roadway Traffic Intelligence")
    
    # Render exactly 3 charts:
    # 1. Traffic Situation Distribution
    # 2. Hour-wise Traffic Analysis
    # 3. Day-wise Traffic Analysis
    
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        # Traffic Situation Distribution Chart
        counts = df["Traffic Situation"].value_counts().reset_index()
        counts.columns = ["Situation", "Count"]
        
        # Color mapping for traffic severity levels
        color_map = {
            "Low": "#22c55e",    # Success Green
            "Normal": "#2563eb", # Primary Blue
            "Heavy": "#f59e0b",  # Warning Orange
            "High": "#ef4444"    # Danger Red
        }
        
        fig1 = px.bar(
            counts, 
            x="Situation", 
            y="Count", 
            color="Situation", 
            title="Traffic Situation Distribution", 
            color_discrete_map=color_map,
            category_orders={"Situation": ["Low", "Normal", "Heavy", "High"]},
            template="plotly_white"
        )
        fig1.update_layout(
            margin=dict(l=20, r=20, t=40, b=20),
            showlegend=False,
            xaxis_title="Congestion Level",
            yaxis_title="Record Count"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with chart_col2:
        # Hour-wise Traffic Analysis Chart
        hourly = df.groupby("Hour")["Total"].mean().reset_index()
        fig2 = px.line(
            hourly, 
            x="Hour", 
            y="Total", 
            markers=True, 
            title="Hour-wise Average Traffic Analysis", 
            template="plotly_white"
        )
        fig2.update_traces(line_color="#2563eb", marker=dict(size=6, color="#1d4ed8"))
        fig2.update_layout(
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis_title="Hour of the Day (24h)",
            yaxis_title="Average Vehicle Count"
        )
        st.plotly_chart(fig2, use_container_width=True)

    # 3. Day-wise Traffic Analysis Chart (Full Width or centered)
    st.markdown("<br>", unsafe_allow_html=True)
    day_col, flow_col = st.columns([3, 2])
    with day_col:
        # Sort daywise by typical calendar order
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        
        daywise = df.groupby("Day of the week").size().reset_index(name="Count")
        # Apply categorisation for sorting
        daywise["Day of the week"] = pd.Categorical(daywise["Day of the week"], categories=day_order, ordered=True)
        daywise = daywise.sort_values("Day of the week")
        
        fig3 = px.bar(
            daywise, 
            x="Day of the week", 
            y="Count", 
            title="Day-wise Dataset Analysis", 
            template="plotly_white"
        )
        fig3.update_traces(marker_color="#0ea5e9")
        fig3.update_layout(
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis_title="Day of the Week",
            yaxis_title="Record Count"
        )
        st.plotly_chart(fig3, use_container_width=True)

    # Vertical Project Workflow
    with flow_col:
        st.markdown(
            """
            <div class='card' style='padding: 1.5rem;'>
                <h3 style='margin-top:0; font-weight:800; color:#0f172a; text-align:center;'>Project Workflow</h3>
                <div style='display:flex; flex-direction:column; align-items:center; gap:0.25rem; font-family:"Plus Jakarta Sans",sans-serif;'>
                    <div style='padding:0.5rem 1.5rem; border-radius:10px; background:#eff6ff; border:1px solid #bfdbfe; font-weight:700; color:#1e40af; width: 230px; text-align:center; font-size:0.85rem;'>Dataset</div>
                    <div style='font-size:1.15rem; color:#64748b; font-weight:800;'>↓</div>
                    <div style='padding:0.5rem 1.5rem; border-radius:10px; background:#eff6ff; border:1px solid #bfdbfe; font-weight:700; color:#1e40af; width: 230px; text-align:center; font-size:0.85rem;'>Data Cleaning</div>
                    <div style='font-size:1.15rem; color:#64748b; font-weight:800;'>↓</div>
                    <div style='padding:0.5rem 1.5rem; border-radius:10px; background:#eff6ff; border:1px solid #bfdbfe; font-weight:700; color:#1e40af; width: 230px; text-align:center; font-size:0.85rem;'>Feature Engineering</div>
                    <div style='font-size:1.15rem; color:#64748b; font-weight:800;'>↓</div>
                    <div style='padding:0.5rem 1.5rem; border-radius:10px; background:#eff6ff; border:1px solid #bfdbfe; font-weight:700; color:#1e40af; width: 230px; text-align:center; font-size:0.85rem;'>Model Training</div>
                    <div style='font-size:1.15rem; color:#64748b; font-weight:800;'>↓</div>
                    <div style='padding:0.5rem 1.5rem; border-radius:10px; background:#eff6ff; border:1px solid #bfdbfe; font-weight:700; color:#1e40af; width: 230px; text-align:center; font-size:0.85rem;'>Traffic Prediction</div>
                    <div style='font-size:1.15rem; color:#64748b; font-weight:800;'>↓</div>
                    <div style='padding:0.5rem 1.5rem; border-radius:10px; background:#eff6ff; border:1px solid #bfdbfe; font-weight:700; color:#1e40af; width: 230px; text-align:center; font-size:0.85rem;'>PDF Report Generation</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
