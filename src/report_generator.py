from datetime import datetime
from pathlib import Path
from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports" / "generated_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def save_prediction_report(prediction_result: dict, input_values: dict) -> Path:
    """Generate a high-quality PDF report for the latest traffic prediction."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf_filename = f"traffic_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf_path = REPORTS_DIR / pdf_filename

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    
    # 1. Header Banner
    pdf.set_fill_color(37, 99, 235)  # #2563eb Traffic Blue
    pdf.rect(0, 0, 210, 38, "F")
    
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(190, 12, txt="AI-Powered Smart Traffic Congestion Prediction System", ln=1, align="C")
    
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(190, 6, txt="Professional Traffic Analytics & Forecast Report", ln=1, align="C")
    pdf.ln(12)  # Move down past the banner

    # 2. Document Title & Timestamp
    pdf.set_text_color(15, 23, 42)  # Dark slate
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(100, 8, txt="Prediction Analysis Report", ln=0)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(100, 116, 139)  # Gray text
    pdf.cell(90, 8, txt=f"Generated: {timestamp}", ln=1, align="R")
    pdf.ln(4)
    
    # Decorative line
    pdf.set_draw_color(226, 232, 240)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # 3. Input Values Table
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(190, 8, txt="Input Parameters (Vehicle Counts & Time)", ln=1)
    pdf.ln(2)
    
    # Table Header
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(95, 8, txt=" Parameter Description", border=1, ln=0, fill=True)
    pdf.cell(95, 8, txt=" Value", border=1, ln=1, fill=True)
    
    # Table Content
    pdf.set_font("Helvetica", "", 10)
    inputs_list = [
        ("Time of Detection", str(input_values.get("Time", "-"))),
        ("Day of Week", str(input_values.get("Day of the week", "-"))),
        ("Car Count", str(input_values.get("CarCount", 0))),
        ("Bike Count", str(input_values.get("BikeCount", 0))),
        ("Bus Count", str(input_values.get("BusCount", 0))),
        ("Truck Count", str(input_values.get("TruckCount", 0))),
        ("Total Vehicles (Calculated)", str(prediction_result.get("total_vehicles", 0)))
    ]
    
    for label, val in inputs_list:
        pdf.cell(95, 8, txt=f" {label}", border=1, ln=0)
        pdf.cell(95, 8, txt=f" {val}", border=1, ln=1)
    
    pdf.ln(8)

    # 4. Model Prediction Section
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(190, 8, txt="AI Model Congestion Forecasting Results", ln=1)
    pdf.ln(2)
    
    # Prediction details styled box
    pdf.set_fill_color(239, 246, 255)  # Light blue background
    pdf.set_draw_color(191, 219, 254)  # Light blue border
    pdf.rect(10, pdf.get_y(), 190, 48, "FD")
    
    # Situation and Score
    pdf.set_xy(15, pdf.get_y() + 4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(60, 8, txt="Predicted Traffic Situation:", ln=0)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(37, 99, 235)  # Blue
    pdf.cell(120, 8, txt=str(prediction_result.get("predicted_class", "-")).upper(), ln=1)
    
    pdf.set_x(15)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(60, 8, txt="Model Confidence Score:", ln=0)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(120, 8, txt=f"{prediction_result.get('confidence', 0.0):.2f}%", ln=1)

    # Risk level
    pdf.set_x(15)
    pdf.cell(60, 8, txt="Congestion Risk Level:", ln=0)
    pdf.set_font("Helvetica", "B", 11)
    risk = prediction_result.get("risk_level", "-")
    if "High" in risk:
        pdf.set_text_color(220, 38, 38)  # Red for high risk
    else:
        pdf.set_text_color(21, 128, 61)  # Green for normal/low
    pdf.cell(120, 8, txt=risk, ln=1)
    
    # Recommendation (multi-line wrap)
    pdf.set_x(15)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(60, 8, txt="System Recommendation:", ln=0)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(120, 8, txt=str(prediction_result.get("recommendation", "-")))
    
    pdf.ln(16)
    
    # 5. Footer Disclaimer
    pdf.set_text_color(148, 163, 184)
    pdf.set_font("Helvetica", "I", 8)
    pdf.cell(190, 8, txt="This report is generated dynamically by the Smart Traffic Congestion Prediction System ML model.", ln=1, align="C")
    pdf.cell(190, 4, txt="Decisions should be validated with live road sensors and official municipal travel bulletins.", ln=1, align="C")
    
    pdf.output(str(pdf_path))
    return pdf_path
