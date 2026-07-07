import json
from pathlib import Path

import pandas as pd

from src.preprocessing import clean_dataset, load_artifacts

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def predict_traffic(input_payload: dict) -> dict:
    """Predict traffic situation for a single payload."""
    model, encoder, _ = load_artifacts()
    payload = {
        "Time": input_payload.get("Time", "08:30"),
        "Date": input_payload.get("Date", 10),
        "Day of the week": input_payload.get("Day of the week", "Monday"),
        "CarCount": float(input_payload.get("CarCount", 0)),
        "BikeCount": float(input_payload.get("BikeCount", 0)),
        "BusCount": float(input_payload.get("BusCount", 0)),
        "TruckCount": float(input_payload.get("TruckCount", 0)),
        "Total": float(input_payload.get("Total", 0)),
        "Traffic Situation": "Low",
    }

    df = pd.DataFrame([payload])
    cleaned = clean_dataset(df)
    cleaned["Total"] = cleaned[["CarCount", "BikeCount", "BusCount", "TruckCount"]].sum(axis=1)

    feature_columns = ["Hour", "DayEncoded", "CarCount", "BikeCount", "BusCount", "TruckCount", "Total"]
    features = cleaned[feature_columns]

    prediction_index = model.predict(features)[0]
    prediction_label = encoder.inverse_transform([prediction_index])[0]
    probabilities = model.predict_proba(features)[0]
    confidence = max(probabilities) * 100

    risk_level = {
        "Low": "Low Risk",
        "Normal": "Medium Risk",
        "Heavy": "High Risk",
        "High": "Very High Risk",
    }.get(prediction_label, "Medium Risk")

    recommendations = {
        "Low": "Traffic flow is smooth. Enjoy your journey!",
        "Normal": "Moderate traffic. Expect standard travel times.",
        "Heavy": "Consider using alternative routes due to traffic congestion.",
        "High": "Avoid this route if possible due to heavy congestion.",
    }

    return {
        "predicted_class": prediction_label,
        "confidence": round(float(confidence), 2),
        "risk_level": risk_level,
        "recommendation": recommendations.get(prediction_label, "Please plan ahead."),
        "total_vehicles": int(cleaned["Total"].iloc[0]),
    }


def get_model_metrics() -> dict:
    """Load the saved training metrics if available."""
    metrics_path = PROJECT_ROOT / "reports" / "generated_reports" / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return {}
