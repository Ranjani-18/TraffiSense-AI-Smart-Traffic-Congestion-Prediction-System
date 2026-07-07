import streamlit as st
from src.predict import predict_traffic
from src.report_generator import save_prediction_report

def render_traffic_prediction_page() -> None:
    st.markdown("### 🚦 Real-Time Traffic Prediction")
    st.caption("Adjust roadway inputs to dynamically sum volume and calculate live traffic predictions, confidence rates, and advisories.")
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("#### Input Parameters")
    
    # 1. Input Fields with Emojis & Spacing
    col1, col2 = st.columns(2)
    with col1:
        time_value = st.text_input("🕒 Time of Detection (e.g. HH:MM)", value="08:30", key="pred_time")
        day_of_week = st.selectbox(
            "📅 Day of the Week", 
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            key="pred_day"
        )
    with col2:
        car_count = st.number_input("🚗 Car Count", min_value=0, value=120, step=5, key="pred_cars")
        bike_count = st.number_input("🏍️ Bike Count", min_value=0, value=200, step=5, key="pred_bikes")
        
    col3, col4 = st.columns(2)
    with col3:
        bus_count = st.number_input("🚌 Bus Count", min_value=0, value=25, step=1, key="pred_buses")
    with col4:
        truck_count = st.number_input("🚛 Truck Count", min_value=0, value=15, step=1, key="pred_trucks")

    # 2. Dynamic Calculation of Total Vehicles
    total_vehicles = int(car_count + bike_count + bus_count + truck_count)
    
    # CSS Animation & Premium design for Total Vehicles Card
    st.markdown(
        f"""
        <style>
            @keyframes pulse-animation {{
                0% {{ transform: scale(1); }}
                50% {{ transform: scale(1.02); }}
                100% {{ transform: scale(1); }}
            }}
            .pulse-counter {{
                display: inline-block;
                font-size: 3.25rem !important;
                font-weight: 900 !important;
                color: #2563eb !important;
                margin-top: 0.25rem !important;
                animation: pulse-animation 2.5s infinite ease-in-out;
            }}
            .breakdown-item {{
                padding: 0.35rem 0.8rem;
                background-color: rgba(255, 255, 255, 0.75);
                border-radius: 8px;
                border: 1px solid rgba(226, 232, 240, 0.8);
                font-size: 0.85rem;
                font-weight: 700;
                color: #334155;
            }}
            /* Adjust colors in dark mode automatically */
            @media (prefers-color-scheme: dark) {{
                .breakdown-item {{
                    background-color: rgba(30, 41, 59, 0.75);
                    border: 1px solid rgba(51, 65, 85, 0.8);
                    color: #e2e8f0;
                }}
            }}
        </style>
        
        <div class='metric-card' style='background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%); border: 2px solid #bfdbfe; margin: 1.5rem 0; text-align: center; padding: 1.5rem; border-radius: 16px; box-shadow: 0 10px 30px rgba(37,99,235,0.06);'>
            <div style='font-size:0.95rem; color:#1e40af; font-weight:700; text-transform:uppercase; letter-spacing:0.08em;'>Total Vehicles (Calculated Live)</div>
            <div class='pulse-counter'>{total_vehicles}</div>
            <div style='display:flex; justify-content:center; gap:0.75rem; margin-top:0.75rem; flex-wrap:wrap;'>
                <span class='breakdown-item'>🚗 Cars: {car_count}</span>
                <span class='breakdown-item'>🏍️ Bikes: {bike_count}</span>
                <span class='breakdown-item'>🚌 Buses: {bus_count}</span>
                <span class='breakdown-item'>🚛 Trucks: {truck_count}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 3. Enhanced Predict Button
    btn_col, spacer = st.columns([1.5, 3.5])
    with btn_col:
        predict_clicked = st.button("🚦 Predict Traffic", use_container_width=True)

    # Prediction Action
    if predict_clicked:
        payload = {
            "Time": time_value,
            "Date": 10,
            "Day of the week": day_of_week,
            "CarCount": float(car_count),
            "BikeCount": float(bike_count),
            "BusCount": float(bus_count),
            "TruckCount": float(truck_count),
            "Total": float(total_vehicles)
        }
        
        with st.spinner("🚦 Querying ML pipeline & calculating congestion index..."):
            try:
                result = predict_traffic(payload)
                st.session_state.last_payload = payload
                st.session_state.last_prediction = result
                st.session_state.prediction_made = True
            except Exception as e:
                st.error(f"Error executing prediction: {e}")
                return

    # 4. Prediction Result Section
    if st.session_state.get("prediction_made", False):
        payload = st.session_state.last_payload
        result = st.session_state.last_prediction
        
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("#### 🏁 Prediction Result Section")
        
        sit_raw = result['predicted_class']
        sit_upper = sit_raw.upper()
        conf = result['confidence']
        risk_raw = result['risk_level']
        risk_upper = risk_raw.upper()
        rec = result['recommendation']
        
        # Color coding configuration based on predicted traffic situation
        if sit_raw == "Low":
            card_theme = {
                "primary": "#22c55e", # Green
                "bg": "#f0fdf4",
                "border": "#bbf7d0",
                "text": "#15803d",
                "icon": "🟢"
            }
        elif sit_raw == "Normal":
            card_theme = {
                "primary": "#2563eb", # Blue
                "bg": "#eff6ff",
                "border": "#bfdbfe",
                "text": "#1d4ed8",
                "icon": "🔵"
            }
        elif sit_raw == "Heavy":
            card_theme = {
                "primary": "#f59e0b", # Orange
                "bg": "#fff7ed",
                "border": "#ffedd5",
                "text": "#b45309",
                "icon": "🟠"
            }
        else: # High
            card_theme = {
                "primary": "#ef4444", # Red
                "bg": "#fef2f2",
                "border": "#fecaca",
                "text": "#b91c1c",
                "icon": "🔴"
            }

        # 4 Large Colored Cards in a Grid Layout
        res_col1, res_col2 = st.columns(2)
        res_col3, res_col4 = st.columns(2)
        
        with res_col1:
            st.markdown(
                f"""
                <div class='card' style='background-color: {card_theme["bg"]}; border: 2px solid {card_theme["border"]}; min-height: 140px; display:flex; flex-direction:column; justify-content:center; box-shadow: 0 6px 16px rgba(0,0,0,0.02);'>
                    <div style='font-size:0.8rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em;'>Traffic Situation</div>
                    <div style='font-size:2rem; font-weight:900; color:{card_theme["primary"]}; margin-top:0.4rem; letter-spacing:-0.02em;'>
                        {card_theme["icon"]} {sit_upper}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        with res_col2:
            st.markdown(
                f"""
                <div class='card' style='background-color: #fcfdfd; border: 1px solid #e2e8f0; min-height: 140px; display:flex; flex-direction:column; justify-content:center; box-shadow: 0 6px 16px rgba(0,0,0,0.01);'>
                    <div style='font-size:0.8rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em;'>Confidence Score</div>
                    <div style='font-size:2rem; font-weight:900; color:#0f766e; margin-top:0.4rem; letter-spacing:-0.02em;'>
                        🎯 {conf:.1f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with res_col3:
            st.markdown(
                f"""
                <div class='card' style='background-color: {card_theme["bg"]}; border: 2px solid {card_theme["border"]}; min-height: 140px; display:flex; flex-direction:column; justify-content:center; box-shadow: 0 6px 16px rgba(0,0,0,0.02);'>
                    <div style='font-size:0.8rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em;'>Risk Level</div>
                    <div style='font-size:1.75rem; font-weight:900; color:{card_theme["text"]}; margin-top:0.4rem; letter-spacing:-0.01em;'>
                        ⚠️ {risk_upper}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with res_col4:
            st.markdown(
                f"""
                <div class='card' style='background-color: #fcfdfd; border: 1px solid #e2e8f0; min-height: 140px; display:flex; flex-direction:column; justify-content:center; box-shadow: 0 6px 16px rgba(0,0,0,0.01);'>
                    <div style='font-size:0.8rem; color:#64748b; font-weight:700; text-transform:uppercase; letter-spacing:0.08em;'>Recommendation</div>
                    <div style='font-size:0.95rem; font-weight:700; color:#1e293b; margin-top:0.5rem; line-height: 1.5;'>
                        💡 {rec}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        # PDF Generation Options
        st.markdown("<br>", unsafe_allow_html=True)
        pdf_col, spacer_pdf = st.columns([2, 3])
        with pdf_col:
            if st.button("📄 Generate PDF Report", use_container_width=True):
                try:
                    pdf_path = save_prediction_report(result, payload)
                    st.success(f"Report Generated: {pdf_path.name}")
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Report PDF",
                            data=f.read(),
                            file_name=pdf_path.name,
                            mime="application/pdf",
                            use_container_width=True
                        )
                except Exception as e:
                    st.error(f"Error generating PDF: {e}")
