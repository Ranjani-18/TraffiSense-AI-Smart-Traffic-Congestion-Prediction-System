from pathlib import Path
import streamlit as st
from datetime import datetime

from src.predict import predict_traffic
from src.report_generator import save_prediction_report

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports" / "generated_reports"


def render_download_report_page() -> None:
    st.markdown("### 📄 Analytical Report Center")
    st.caption("Generate, inspect, and download official PDF reports containing machine learning forecasts and road volume metrics.")
    st.markdown("<br>", unsafe_allow_html=True)

    # Check if a prediction has been run in the session
    prediction_made = st.session_state.get("prediction_made", False)

    if prediction_made:
        payload = st.session_state.last_payload
        result = st.session_state.last_prediction
        
        st.success("✅ Active Prediction Session Found!")
        
        # Display Preview of the Report
        st.markdown("#### Report Preview")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"""
                <div class='card'>
                    <h5 style='margin-top:0; color:#1e3a8a; font-weight:700;'>Telemetry Parameters</h5>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>
                        <span style='color:#64748b;'>Time of Detection</span>
                        <span style='font-weight:700; color:#0f172a;'>{payload.get('Time')}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>
                        <span style='color:#64748b;'>Day of the Week</span>
                        <span style='font-weight:700; color:#0f172a;'>{payload.get('Day of the week')}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>
                        <span style='color:#64748b;'>Car Count</span>
                        <span style='font-weight:700; color:#0f172a;'>{int(payload.get('CarCount'))}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>
                        <span style='color:#64748b;'>Bike Count</span>
                        <span style='font-weight:700; color:#0f172a;'>{int(payload.get('BikeCount'))}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>
                        <span style='color:#64748b;'>Bus Count</span>
                        <span style='font-weight:700; color:#0f172a;'>{int(payload.get('BusCount'))}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.4rem;'>
                        <span style='color:#64748b;'>Truck Count</span>
                        <span style='font-weight:700; color:#0f172a;'>{int(payload.get('TruckCount'))}</span>
                    </div>
                    <hr style='margin: 0.5rem 0; border:none; border-top:1px solid #e2e8f0;' />
                    <div style='display:flex; justify-content:space-between;'>
                        <span style='color:#1e40af; font-weight:700;'>Total Vehicles</span>
                        <span style='font-weight:800; color:#1d4ed8;'>{result.get('total_vehicles')}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        with col2:
            sit = result.get('predicted_class')
            if sit == "Low":
                color = "#22c55e"
            elif sit == "Normal":
                color = "#2563eb"
            elif sit == "Heavy":
                color = "#f59e0b"
            else:
                color = "#ef4444"
                
            st.markdown(
                f"""
                <div class='card'>
                    <h5 style='margin-top:0; color:#1e3a8a; font-weight:700;'>Classifier Outputs</h5>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.5rem;'>
                        <span style='color:#64748b;'>Predicted Situation</span>
                        <span style='font-weight:800; color:{color};'>{sit}</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.5rem;'>
                        <span style='color:#64748b;'>Confidence Score</span>
                        <span style='font-weight:700; color:#0f766e;'>{result.get('confidence')}%</span>
                    </div>
                    <div style='display:flex; justify-content:space-between; margin-bottom:0.5rem;'>
                        <span style='color:#64748b;'>Congestion Risk Level</span>
                        <span style='font-weight:700; color:#b91c1c;'>{result.get('risk_level')}</span>
                    </div>
                    <div style='margin-top:0.75rem;'>
                        <span style='color:#64748b; font-size:0.85rem; display:block; margin-bottom:0.25rem; font-weight:600;'>System Routing Advice:</span>
                        <span style='font-size:0.9rem; color:#1e293b; line-height:1.4;'>💡 {result.get('recommendation')}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Download actions
        st.markdown("<br>", unsafe_allow_html=True)
        pdf_col, spacer = st.columns([2, 3])
        
        with pdf_col:
            if st.button("Generate Official PDF Report", use_container_width=True):
                try:
                    report_path = save_prediction_report(result, payload)
                    st.session_state.last_report_path = report_path
                    st.success(f"Report Compiled successfully: {report_path.name}")
                except Exception as e:
                    st.error(f"Error compiling PDF: {e}")

            if st.session_state.get("last_report_path"):
                report_path = st.session_state.last_report_path
                try:
                    with open(report_path, "rb") as handle:
                        st.download_button(
                            label="📥 Download PDF Report", 
                            data=handle.read(), 
                            file_name=report_path.name, 
                            mime="application/pdf",
                            use_container_width=True
                        )
                except Exception as e:
                    st.error(f"Error loading PDF: {e}")

    else:
        # Prompt user to go to prediction page or generate sample report
        st.warning("⚠️ No recent prediction found in this session.")
        st.info("💡 Run a prediction on the **🚦 Traffic Prediction** page first, or click the button below to generate a report using default sample data.")
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Sample Data Demonstration")
        
        sample_col, spacer_sample = st.columns([2.5, 2.5])
        with sample_col:
            if st.button("Generate & Download Sample Report", use_container_width=True):
                sample_payload = {
                    "Time": "08:30",
                    "Date": 10,
                    "Day of the week": "Monday",
                    "CarCount": 120.0,
                    "BikeCount": 200.0,
                    "BusCount": 25.0,
                    "TruckCount": 15.0,
                    "Total": 360.0
                }
                
                try:
                    # Run predictions using sample data
                    sample_result = predict_traffic(sample_payload)
                    sample_report_path = save_prediction_report(sample_result, sample_payload)
                    
                    st.success(f"Sample PDF compiled successfully!")
                    
                    with open(sample_report_path, "rb") as handle:
                        st.download_button(
                            label="📥 Download Sample PDF",
                            data=handle.read(),
                            file_name=sample_report_path.name,
                            mime="application/pdf",
                            use_container_width=True
                        )
                except Exception as e:
                    st.error(f"Error compiling sample report: {e}")

    # Available Reports Log
    st.markdown("<br><hr style='border: none; border-top: 1px solid rgba(226, 232, 240, 0.5);' />", unsafe_allow_html=True)
    st.markdown("#### 🗃️ Archives of Compiled Reports")
    st.caption("Here is a list of previously generated PDF report files currently residing on this server:")
    
    pdf_files = sorted(REPORTS_DIR.glob("*.pdf"), reverse=True) if REPORTS_DIR.exists() else []
    if pdf_files:
        for idx, pdf_path in enumerate(pdf_files[:10]):  # Show up to 10 latest files
            file_stats = pdf_path.stat()
            size_kb = file_stats.st_size / 1024
            mod_time = datetime.fromtimestamp(file_stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            st.markdown(f"📄 `{pdf_path.name}` ({size_kb:.1f} KB) - *Compiled: {mod_time}*")
        if len(pdf_files) > 10:
            st.caption(f"... and {len(pdf_files) - 10} older report files.")
    else:
        st.info("No report files found in the server cache directory.")
