import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.train import train_models

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "reports" / "generated_reports" / "metrics.json"


def render_model_performance_page() -> None:
    st.markdown("### 📈 Model Performance & Diagnostic Evaluation")
    st.caption("Inspect key accuracy indicators, matrix correlations, and feature weights of the trained traffic classifiers.")
    st.markdown("<br>", unsafe_allow_html=True)

    # Load metrics from file if available
    metrics = None
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as handle:
                metrics = json.load(handle)
        except Exception:
            pass

    # Ensure we show the KPIs if they exist, else we show zero/loading states
    acc = metrics.get("accuracy", 0.0) * 100 if metrics else 0.0
    prec = metrics.get("precision", 0.0) * 100 if metrics else 0.0
    rec = metrics.get("recall", 0.0) * 100 if metrics else 0.0
    f1 = metrics.get("f1", 0.0) * 100 if metrics else 0.0

    # 4 Metric Cards for Accuracy, Precision, Recall, F1 Score
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>Accuracy</div>
                <div style='font-size:1.85rem; font-weight:800; color:#2563eb; margin-top:0.25rem;'>{acc:.2f}%</div>
                <div style='font-size:0.75rem; color:#2563eb; font-weight:600; margin-top:0.15rem;'>🎯 Exact Predictions</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>Precision</div>
                <div style='font-size:1.85rem; font-weight:800; color:#0f766e; margin-top:0.25rem;'>{prec:.2f}%</div>
                <div style='font-size:0.75rem; color:#0f766e; font-weight:600; margin-top:0.15rem;'>🔍 Low False Positives</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>Recall</div>
                <div style='font-size:1.85rem; font-weight:800; color:#b45309; margin-top:0.25rem;'>{rec:.2f}%</div>
                <div style='font-size:0.75rem; color:#b45309; font-weight:600; margin-top:0.15rem;'>⚡ Congestion Detection</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div style='font-size:0.85rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;'>F1 Score</div>
                <div style='font-size:1.85rem; font-weight:800; color:#6d28d9; margin-top:0.25rem;'>{f1:.2f}%</div>
                <div style='font-size:0.75rem; color:#6d28d9; font-weight:600; margin-top:0.15rem;'>⚖️ Balanced Metric</div>
            </div>
            """, 
            unsafe_allow_html=True
        )

    st.markdown("<br><hr style='border: none; border-top: 1px solid rgba(226, 232, 240, 0.5);' />", unsafe_allow_html=True)

    # Evaluate Model Action Section
    st.markdown("#### Model Validation & Diagnostic Run")
    st.caption("Clicking the button below will run the machine learning classification validation, compute the confusion matrix, and extract feature weights.")
    
    eval_col, spacer = st.columns([1.5, 3.5])
    with eval_col:
        evaluate_clicked = st.button("Evaluate Model", use_container_width=True)

    if evaluate_clicked:
        with st.spinner("Retraining and evaluating model..."):
            try:
                results = train_models()
                st.session_state.model_metrics = results["best_metrics"]
                st.session_state.model_results = results
                st.session_state.evaluated = True
                st.success("Model evaluation completed successfully!")
                
                # Reload metrics after training
                if METRICS_PATH.exists():
                    with open(METRICS_PATH, "r", encoding="utf-8") as handle:
                        metrics = json.load(handle)
            except Exception as e:
                st.error(f"Error during model evaluation: {e}")
                return

    # Check if we should display details
    if st.session_state.get("evaluated", False):
        if metrics is None:
            st.error("Could not load metrics database. Please check file permissions.")
            return
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Row 1: Confusion Matrix & Classification Report side-by-side
        matrix_col, report_col = st.columns([1, 1.2])
        
        with matrix_col:
            st.markdown("#### 🎯 Confusion Matrix")
            classes = ["Heavy", "High", "Low", "Normal"]
            cm_values = metrics.get("confusion_matrix", [])
            
            if cm_values:
                # Plotly heatmap for Confusion Matrix
                fig_cm = px.imshow(
                    cm_values,
                    x=classes,
                    y=classes,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
                    template="plotly_white"
                )
                fig_cm.update_layout(
                    margin=dict(l=10, r=10, t=30, b=10),
                    height=320,
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_cm, use_container_width=True)
            else:
                st.info("No confusion matrix values found.")

        with report_col:
            st.markdown("#### 📄 Classification Report")
            report = metrics.get("classification_report", {})
            if report:
                report_df = pd.DataFrame(report).T
                # Filter out average scores for cleaner representation
                report_clean = report_df.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
                
                # Format columns
                report_clean.columns = ["Precision", "Recall", "F1-Score", "Support"]
                st.dataframe(report_clean.style.format(precision=4), use_container_width=True)
                
                st.markdown(
                    f"""
                    <div class='card' style='padding:0.75rem 1rem; margin-top:0.5rem; font-size:0.85rem;'>
                        <strong>Summary Stats:</strong><br>
                        • Training set samples: <strong>{metrics.get('train_samples', 0)}</strong><br>
                        • Holdout testing set samples: <strong>{metrics.get('test_samples', 0)}</strong><br>
                        • Train/Test separation validated: <strong>{'Yes' if metrics.get('train_test_separated') else 'No'}</strong>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.info("No classification report data found.")

        # Row 2: Feature Importance Chart
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 🔍 Feature Importance Analysis")
        importances_dict = metrics.get("feature_importances", {})
        
        if importances_dict:
            # Map columns to readable names
            name_mapping = {
                "Hour": "Hour of Detection",
                "DayEncoded": "Day of the Week",
                "CarCount": "Cars",
                "BikeCount": "Bikes",
                "BusCount": "Buses",
                "TruckCount": "Trucks",
                "Total": "Total Volume Count"
            }
            
            imp_df = pd.DataFrame({
                "Feature": [name_mapping.get(k, k) for k in importances_dict.keys()],
                "Weight": list(importances_dict.values())
            }).sort_values("Weight", ascending=True) # Ascending because Plotly y-axis categoryorder total ascending starts from bottom
            
            fig_imp = px.bar(
                imp_df,
                x="Weight",
                y="Feature",
                orientation="h",
                color="Weight",
                color_continuous_scale="Blues",
                template="plotly_white"
            )
            fig_imp.update_layout(
                margin=dict(l=20, r=20, t=30, b=20),
                height=320,
                coloraxis_showscale=False,
                xaxis_title="Normalized Weight / Gini Importance",
                yaxis_title="Input Feature"
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("No feature importance weights found.")
            
    else:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("⚡ Click the **Evaluate Model** button above to execute validation testing, plot the confusion matrix, and view classifier diagnostics.")
