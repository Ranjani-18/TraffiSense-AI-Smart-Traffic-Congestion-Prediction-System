import pickle
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Traffic.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: str | None = None) -> pd.DataFrame:
    """Load the traffic dataset from disk."""
    dataset_path = Path(path) if path else DATA_PATH
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    return pd.read_csv(dataset_path, dtype={"Time": str})


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the traffic dataset and prepare it for model training."""
    cleaned = df.copy()
    cleaned.columns = [col.strip() for col in cleaned.columns]

    # Cast Time and Day of the week explicitly to pandas string dtype to prevent Arrow conversion warnings
    cleaned["Time"] = cleaned["Time"].astype(str).str.strip().astype("string")
    cleaned["Date"] = pd.to_numeric(cleaned["Date"], errors="coerce")
    cleaned["Day of the week"] = cleaned["Day of the week"].astype(str).str.strip().astype("string")
    for col in ["CarCount", "BikeCount", "BusCount", "TruckCount", "Total"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=["Traffic Situation"])
    cleaned = cleaned.fillna({"CarCount": 0, "BikeCount": 0, "BusCount": 0, "TruckCount": 0, "Total": 0, "Date": 0})

    cleaned["Hour"] = cleaned["Time"].apply(extract_hour)
    cleaned["DayEncoded"] = cleaned["Day of the week"].map(day_to_number)
    cleaned["TotalVehicles"] = cleaned[["CarCount", "BikeCount", "BusCount", "TruckCount"]].sum(axis=1)
    cleaned["Total"] = cleaned["Total"].fillna(cleaned["TotalVehicles"])

    cleaned["Traffic Situation"] = cleaned["Traffic Situation"].astype(str).str.strip().str.lower()
    cleaned["Traffic Situation"] = cleaned["Traffic Situation"].replace({
        "low": "Low",
        "normal": "Normal",
        "heavy": "Heavy",
        "high": "High",
    })
    return cleaned


def extract_hour(time_value: str) -> int:
    """Convert a time string such as 08:30 or 12:00:00 AM into an hour value."""
    if pd.isna(time_value):
        return 0
    text = str(time_value).strip()
    
    # Try parsing via pandas to_datetime which handles AM/PM and 24h automatically
    try:
        dt = pd.to_datetime(text, errors="raise")
        return int(dt.hour)
    except Exception:
        pass
        
    # Fallback manual parsing if datetime parser fails
    if ":" in text:
        try:
            parts = text.split(":")
            h = int(parts[0])
            # Check for PM
            if "pm" in text.lower() and h < 12:
                h += 12
            elif "am" in text.lower() and h == 12:
                h = 0
            return h
        except ValueError:
            return 0
    return 0


def day_to_number(day_name: str) -> int:
    """Map weekday names to numeric values."""
    mapping = {
        "monday": 0,
        "tuesday": 1,
        "wednesday": 2,
        "thursday": 3,
        "friday": 4,
        "saturday": 5,
        "sunday": 6,
    }
    return mapping.get(str(day_name).strip().lower(), 0)


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    """Prepare feature matrix and target labels for training."""
    feature_columns = ["Hour", "DayEncoded", "CarCount", "BikeCount", "BusCount", "TruckCount", "Total"]
    features = df[feature_columns].copy()
    labels = df["Traffic Situation"]
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    return features, pd.Series(encoded_labels, index=df.index), encoder


def save_artifacts(model, encoder, scaler=None) -> None:
    """Persist the trained model and label encoder to disk."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "traffic_model.pkl")
    joblib.dump(encoder, MODELS_DIR / "label_encoder.pkl")
    if scaler is not None:
        joblib.dump(scaler, MODELS_DIR / "scaler.pkl")


def load_artifacts() -> tuple[object, LabelEncoder, object | None]:
    """Load the saved model and encoder from disk."""
    model_path = MODELS_DIR / "traffic_model.pkl"
    encoder_path = MODELS_DIR / "label_encoder.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    if not model_path.exists() or not encoder_path.exists():
        raise FileNotFoundError("Model artifacts not found. Train the model first.")

    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)

    scaler = None
    if scaler_path.exists() and scaler_path.stat().st_size > 0:
        try:
            scaler = joblib.load(scaler_path)
        except (EOFError, ValueError, pickle.UnpicklingError):
            scaler = None

    return model, encoder, scaler
