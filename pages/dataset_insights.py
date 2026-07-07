from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import clean_dataset, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Traffic.csv"


def render_dataset_insights_page() -> None:
    df = clean_dataset(load_dataset(DATA_PATH))

    st.markdown("### 📊 Dataset Insights & Analytics")
    st.caption("Deep-dive exploration of raw telemetry values, statistical summaries, and categorical distributions.")
    st.markdown("<br>", unsafe_allow_html=True)

    # 1. Dataset Preview
    st.markdown("#### 🔍 Dataset Preview (First 10 Rows)")
    st.dataframe(df.head(10), use_container_width=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # 2. Shape, Missing Values, and Data Types
    stat_col1, stat_col2 = st.columns([1, 1])
    
    with stat_col1:
        st.markdown("#### 📏 Structural Attributes")
        
        # Structure information cards
        st.markdown(
            f"""
            <div class='card'>
                <div style='display:flex; justify-content:space-between; margin-bottom:0.75rem;'>
                    <span style='color:#64748b; font-weight:600;'>Dataset Shape</span>
                    <span style='color:#0f172a; font-weight:800;'>{df.shape[0]} rows × {df.shape[1]} columns</span>
                </div>
                <div style='display:flex; justify-content:space-between;'>
                    <span style='color:#64748b; font-weight:600;'>Total Missing Values</span>
                    <span style='color:#10b981; font-weight:800;'>{int(df.isna().sum().sum())} (Cleaned)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Missing values per column table
        st.markdown("##### Missing Values by Column")
        missing_df = pd.DataFrame({
            "Column Name": df.columns,
            "Missing Values": df.isna().sum().values
        })
        st.dataframe(missing_df, use_container_width=True, hide_index=True)

    with stat_col2:
        st.markdown("#### 💾 Column Schema & Data Types")
        
        # Column schema table
        schema_df = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": [str(t) for t in df.dtypes.values]
        })
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. Statistical Summary
    st.markdown("#### 📉 Statistical Summary (Numeric Features)")
    st.dataframe(df.describe(include="all").fillna("-"), use_container_width=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Interactive Plotly Charts
    st.markdown("#### 📈 Core Traffic Visualization Charts")
    
    # Grid Row 1: Situation Distribution & Vehicle Count Analysis (Pie)
    chart_row1_col1, chart_row1_col2 = st.columns(2)
    
    with chart_row1_col1:
        # Traffic Situation Distribution
        counts = df["Traffic Situation"].value_counts().reset_index()
        counts.columns = ["Situation", "Count"]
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
            title="Traffic Situation Class Frequencies", 
            color_discrete_map=color_map,
            category_orders={"Situation": ["Low", "Normal", "Heavy", "High"]},
            template="plotly_white"
        )
        fig1.update_layout(margin=dict(l=20, r=20, t=40, b=20), showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)

    with chart_row1_col2:
        # Vehicle Count Analysis (Pie)
        vehicle_totals = df[["CarCount", "BikeCount", "BusCount", "TruckCount"]].sum().reset_index()
        vehicle_totals.columns = ["Vehicle Type", "Total Count"]
        
        # Map nice vehicle names
        vehicle_totals["Vehicle Type"] = vehicle_totals["Vehicle Type"].replace({
            "CarCount": "Cars",
            "BikeCount": "Bikes",
            "BusCount": "Buses",
            "TruckCount": "Trucks"
        })
        
        fig2 = px.pie(
            vehicle_totals, 
            names="Vehicle Type", 
            values="Total Count", 
            title="Total Vehicle Count Breakdown", 
            color_discrete_sequence=px.colors.qualitative.Safe,
            template="plotly_white",
            hole=0.4
        )
        fig2.update_layout(margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    # Grid Row 2: Hour-wise & Day-wise Analyses
    chart_row2_col1, chart_row2_col2 = st.columns(2)
    
    with chart_row2_col1:
        # Hour-wise Traffic Analysis
        hourly = df.groupby("Hour")["Total"].mean().reset_index()
        fig3 = px.line(
            hourly, 
            x="Hour", 
            y="Total", 
            markers=True, 
            title="Hourly Volume Profile (24-Hour Cycle)", 
            template="plotly_white"
        )
        fig3.update_traces(line_color="#2563eb", marker=dict(size=5))
        fig3.update_layout(margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig3, use_container_width=True)

    with chart_row2_col2:
        # Day-wise Traffic Analysis (Sorted)
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        daywise = df.groupby("Day of the week").size().reset_index(name="Count")
        daywise["Day of the week"] = pd.Categorical(daywise["Day of the week"], categories=day_order, ordered=True)
        daywise = daywise.sort_values("Day of the week")
        
        fig4 = px.bar(
            daywise, 
            x="Day of the week", 
            y="Count", 
            title="Weekly Record Density", 
            template="plotly_white"
        )
        fig4.update_traces(marker_color="#0ea5e9")
        fig4.update_layout(margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig4, use_container_width=True)

    # Grid Row 3: Correlation Heatmap
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 🗺️ Multi-Variable Correlation Heatmap")
    
    numeric_cols = ["CarCount", "BikeCount", "BusCount", "TruckCount", "Total", "Hour", "DayEncoded"]
    numeric_df = df[numeric_cols].copy()
    
    # Rename columns for clarity in heatmap
    numeric_df.columns = ["Cars", "Bikes", "Buses", "Trucks", "Total Vehicles", "Hour of Day", "Day of Week"]
    corr = numeric_df.corr()
    
    fig5 = go.Figure(
        data=go.Heatmap(
            z=corr.values, 
            x=corr.columns, 
            y=corr.columns, 
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=corr.values.round(2),
            texttemplate="%{text}",
            textfont=dict(size=10, family="Plus Jakarta Sans")
        )
    )
    fig5.update_layout(
        title="Pearson Correlation Heatmap (Continuous Features)",
        template="plotly_white",
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(tickangle=35)
    )
    st.plotly_chart(fig5, use_container_width=True)
