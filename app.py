import streamlit as st
import json
import os
from pathlib import Path

# 1. Clean up unwanted pages programmatically
def cleanup_unwanted_files() -> None:
    pages_dir = Path(__file__).resolve().parent / "pages"
    allowed_pages = {
        "home.py",
        "dataset_insights.py",
        "traffic_prediction.py",
        "model_performance.py",
        "download_report.py",
    }
    if pages_dir.exists() and pages_dir.is_dir():
        for item in pages_dir.iterdir():
            if item.is_file() and item.suffix == ".py":
                if item.name not in allowed_pages:
                    try:
                        item.unlink()
                    except Exception:
                        pass

def fix_requirements_file() -> None:
    req_path = Path(__file__).resolve().parent / "requirements.txt"
    if req_path.exists() and req_path.is_dir():
        try:
            import shutil
            shutil.rmtree(req_path)
        except Exception:
            pass
    if not req_path.exists() or req_path.is_dir():
        try:
            req_content = "\n".join([
                "pandas",
                "numpy",
                "scikit-learn",
                "plotly",
                "streamlit",
                "joblib",
                "fpdf",
                "pytest",
            ])
            with open(req_path, "w", encoding="utf-8") as f:
                f.write(req_content)
        except Exception:
            pass

cleanup_unwanted_files()
fix_requirements_file()

# 2. Import page renderers
from pages.home import render_home_page
from pages.dataset_insights import render_dataset_insights_page
from pages.traffic_prediction import render_traffic_prediction_page
from pages.model_performance import render_model_performance_page
from pages.download_report import render_download_report_page
from src.train import train_models

PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_ROOT / "reports" / "generated_reports" / "metrics.json"

# 3. Auto-train model if metrics.json is missing or incomplete
if not METRICS_PATH.exists():
    try:
        train_models()
    except Exception:
        pass
else:
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if "feature_importances" not in data:
            train_models()
    except Exception:
        try:
            train_models()
        except Exception:
            pass

# Set page config
st.set_page_config(
    page_title="AI Traffic Congestion Prediction System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


def set_theme() -> None:
    if "theme" not in st.session_state:
        st.session_state.theme = "light"


def render_header() -> None:
    st.markdown(
        """
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
        <div style="display:flex; justify-content:space-between; align-items:center; padding:1rem 0.5rem 1.5rem 0.5rem; flex-wrap:wrap; gap:1rem; border-bottom: 1px solid rgba(226, 232, 240, 0.8);">
            <div style="display:flex; align-items:center; gap:1.2rem;">
                <div style="width:56px; height:56px; border-radius:18px; background:linear-gradient(135deg,#2563eb,#0ea5e9); display:flex; align-items:center; justify-content:center; font-size:1.6rem; color:white; box-shadow:0 8px 24px rgba(37,99,235,0.25);">🚦</div>
                <div>
                    <div style="font-size:1.65rem; font-weight:800; color:#0f172a; font-family:'Plus Jakarta Sans',sans-serif; letter-spacing:-0.025em;">AI Traffic Congestion Prediction System</div>
                    <div style="font-size:1rem; color:#64748b; font-family:'Plus Jakarta Sans',sans-serif;">Professional smart city traffic diagnostics and forecast engineering</div>
                </div>
            </div>
            <div style="display:flex; gap:0.6rem; flex-wrap:wrap;">
                <span style="padding:0.5rem 1rem; border-radius:999px; background:#eff6ff; color:#2563eb; font-weight:700; font-size:0.85rem; font-family:'Plus Jakarta Sans',sans-serif;">ML Classifier Pipeline</span>
                <span style="padding:0.5rem 1rem; border-radius:999px; background:#ecfeff; color:#0f766e; font-weight:700; font-size:0.85rem; font-family:'Plus Jakarta Sans',sans-serif;">Real-time Analysis</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_theme_css() -> None:
    theme = st.session_state.get("theme", "light")
    if theme == "dark":
        palette = {
            "bg": "#0f172a",
            "panel": "#1e293b",
            "card": "#1e293b",
            "text": "#f8fafc",
            "muted": "#94a3b8",
            "accent": "#38bdf8",
            "border": "#334155",
            "button": "#2563eb",
            "metric_bg": "linear-gradient(135deg, #1e293b, #0f172a)",
            "metric_border": "#334155",
        }
    else:
        palette = {
            "bg": "#f8fafc",
            "panel": "#ffffff",
            "card": "#ffffff",
            "text": "#0f172a",
            "muted": "#64748b",
            "accent": "#2563eb",
            "border": "#e2e8f0",
            "button": "#2563eb",
            "metric_bg": "linear-gradient(135deg, #ffffff, #f8fafc)",
            "metric_border": "#e2e8f0",
        }

    st.markdown(
        f"""
        <style>
            :root {{ color-scheme: {'dark' if theme == 'dark' else 'light'}; }}
            
            /* Apply custom typography */
            html, body, [class*="css"], .stApp {{
                font-family: 'Plus Jakarta Sans', sans-serif !important;
                background-color: {palette['bg']};
                color: {palette['text']};
            }}
            
            .stSidebar > div {{
                background-color: {palette['panel']} !important;
                border-right: 1px solid {palette['border']};
            }}
            
            .block-container {{
                padding-top: 1rem;
                padding-bottom: 3rem;
                background-color: {palette['bg']};
            }}
            
            .card {{
                background: {palette['card']};
                border: 1px solid {palette['border']};
                border-radius: 16px;
                padding: 1.5rem;
                box-shadow: 0 4px 20px rgba(15, 23, 42, 0.03);
                margin-bottom: 1.25rem;
            }}
            
            .metric-card {{
                background: {palette['metric_bg']};
                border: 1px solid {palette['metric_border']};
                border-radius: 14px;
                padding: 1.25rem;
                box-shadow: 0 4px 12px rgba(15, 23, 42, 0.02);
                transition: transform 0.2s, box-shadow 0.2s;
            }}
            
            .metric-card:hover {{
                transform: translateY(-2px);
                box-shadow: 0 8px 24px rgba(37,99,235,0.06);
            }}
            
            /* Button styling */
            .stButton > button {{
                border-radius: 999px !important;
                border: none !important;
                background: linear-gradient(90deg, {palette['accent']}, {palette['button']}) !important;
                color: white !important;
                padding: 0.6rem 1.8rem !important;
                font-weight: 700 !important;
                font-family: 'Plus Jakarta Sans', sans-serif !important;
                box-shadow: 0 4px 14px rgba(37, 99, 235, 0.25) !important;
                transition: transform 0.15s, box-shadow 0.15s !important;
            }}
            
            .stButton > button:hover {{
                transform: translateY(-1px) !important;
                box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35) !important;
            }}
            
            /* Form inputs styling */
            .stTextInput > div > div > input, .stNumberInput > div > div > input {{
                border-radius: 12px !important;
                border: 1px solid {palette['border']} !important;
                background-color: {palette['panel']} !important;
                color: {palette['text']} !important;
                font-family: 'Plus Jakarta Sans', sans-serif !important;
                padding: 0.5rem 0.85rem !important;
                transition: border-color 0.2s, box-shadow 0.2s !important;
            }}
            .stTextInput > div > div > input:focus, .stNumberInput > div > div > input:focus {{
                border-color: {palette['accent']} !important;
                box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15) !important;
            }}
            
            /* Custom Selectbox styling to prevent text clipping */
            .stSelectbox [data-baseweb="select"] {{
                border-radius: 12px !important;
                border: 1px solid {palette['border']} !important;
                background-color: {palette['panel']} !important;
                min-height: 42px !important;
            }}
            .stSelectbox [data-baseweb="select"] > div {{
                color: {palette['text']} !important;
                font-family: 'Plus Jakarta Sans', sans-serif !important;
            }}
            
            /* BaseWeb dropdown popup styling for Light/Dark mode contrast */
            div[data-baseweb="popover"] {{
                z-index: 99999 !important;
            }}
            div[data-baseweb="popover"] ul {{
                background-color: {palette['panel']} !important;
                border: 1px solid {palette['border']} !important;
                border-radius: 12px !important;
                padding: 0.5rem !important;
            }}
            div[data-baseweb="popover"] li {{
                color: {palette['text']} !important;
                font-family: 'Plus Jakarta Sans', sans-serif !important;
                border-radius: 8px !important;
                padding: 0.5rem 0.75rem !important;
                transition: background-color 0.15s !important;
            }}
            div[data-baseweb="popover"] li:hover {{
                background-color: {palette['bg']} !important;
            }}
            
            .stProgress > div > div > div {{
                background: linear-gradient(90deg, {palette['accent']}, {palette['button']});
            }}
            
            /* Table formatting */
            .dataframe {{
                border: 1px solid {palette['border']} !important;
                border-radius: 8px;
                font-family: 'Plus Jakarta Sans', sans-serif !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, callable]:
    st.sidebar.markdown(
        """
        <div style="padding: 1rem 0 0.5rem 0; text-align: center;">
            <div style="font-size: 2.2rem; margin-bottom: 0.25rem;">🚦</div>
            <div style="font-weight: 800; font-size: 1.15rem; color:#2563eb; letter-spacing: -0.01em;">TRAFFIC CONTROL</div>
            <div style="font-size: 0.75rem; color:#64748b;">AI Diagnostics Panel</div>
        </div>
        <hr style="margin: 0.5rem 0 1.25rem 0; border: none; border-top: 1px solid rgba(226, 232, 240, 0.5);" />
        """,
        unsafe_allow_html=True
    )

    pages = {
        "🏠 Home": render_home_page,
        "📊 Dataset Insights": render_dataset_insights_page,
        "🚦 Traffic Prediction": render_traffic_prediction_page,
        "📈 Model Performance": render_model_performance_page,
        "📄 Download Report": render_download_report_page,
    }

    # Style navigation header
    st.sidebar.markdown(
        "<div style='font-size:0.75rem; font-weight:800; color:#94a3b8; margin-bottom:0.4rem; padding-left:0.2rem;'>MAIN NAVIGATION</div>",
        unsafe_allow_html=True
    )
    page_choice = st.sidebar.radio("Navigation", list(pages.keys()), label_visibility="collapsed")
    
    st.sidebar.markdown("<br><br><hr style='border: none; border-top: 1px solid rgba(226, 232, 240, 0.5);' />", unsafe_allow_html=True)
    
    # Theme configuration
    st.sidebar.markdown(
        "<div style='font-size:0.75rem; font-weight:800; color:#94a3b8; margin-bottom:0.4rem; padding-left:0.2rem;'>DISPLAY MODE</div>",
        unsafe_allow_html=True
    )
    theme_choice = st.sidebar.selectbox("Theme Selector", ["Light", "Dark"], label_visibility="collapsed", index=0 if st.session_state.theme == "light" else 1)
    st.session_state.theme = theme_choice.lower()
    
    return page_choice, pages[page_choice]


def main() -> None:
    set_theme()
    apply_theme_css()
    render_header()
    
    # Get active page choice and run it
    selected_page_name, render_page_fn = render_sidebar()
    render_page_fn()


if __name__ == "__main__":
    main()
