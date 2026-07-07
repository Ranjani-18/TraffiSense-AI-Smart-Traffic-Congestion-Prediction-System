import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import clean_dataset, load_dataset, prepare_features, save_artifacts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports" / "generated_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def train_models() -> dict:
    """Train both classifiers, compare metrics, and save the best model."""
    df = load_dataset(PROJECT_ROOT / "data" / "Traffic.csv")
    cleaned = clean_dataset(df)
    features, labels, encoder = prepare_features(cleaned)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "classification_report": classification_report(y_test, y_pred, target_names=encoder.classes_, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

    best_name = max(results, key=lambda key: results[key]["accuracy"])
    best_model = results[best_name]["model"]
    save_artifacts(best_model, encoder)

    feature_columns = ["Hour", "DayEncoded", "CarCount", "BikeCount", "BusCount", "TruckCount", "Total"]
    importances = best_model.feature_importances_.tolist()
    feature_importances = dict(zip(feature_columns, importances))

    metrics_payload = {
        "best_model": best_name,
        "accuracy": round(results[best_name]["accuracy"], 4),
        "precision": round(results[best_name]["precision"], 4),
        "recall": round(results[best_name]["recall"], 4),
        "f1": round(results[best_name]["f1"], 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_test_separated": bool(len(set(X_train.index).intersection(set(X_test.index))) == 0),
        "classification_report": results[best_name]["classification_report"],
        "confusion_matrix": results[best_name]["confusion_matrix"],
        "feature_importances": feature_importances,
    }

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    results["best_model"] = best_name
    results["best_metrics"] = {
        **results[best_name],
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_test_separated": bool(len(set(X_train.index).intersection(set(X_test.index))) == 0),
    }
    return results


if __name__ == "__main__":
    results = train_models()
    print("Best model:", results["best_model"])
    print("Accuracy:", round(results["best_metrics"]["accuracy"], 4))
    print("Train samples:", results["best_metrics"].get("train_samples"))
    print("Test samples:", results["best_metrics"].get("test_samples"))
    print("Train/test separated:", results["best_metrics"].get("train_test_separated"))
    print("Confusion matrix:")
    print(results["best_metrics"].get("confusion_matrix"))
    print("Classification report:")
    print(results["best_metrics"].get("classification_report"))
