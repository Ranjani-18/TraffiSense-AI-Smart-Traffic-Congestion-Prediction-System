import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocessing import clean_dataset, load_dataset
from src.predict import predict_traffic
from src.train import train_models


def test_preprocessing_and_prediction():
    df = load_dataset(Path('data/Traffic.csv'))
    cleaned = clean_dataset(df)
    assert 'Hour' in cleaned.columns
    assert 'DayEncoded' in cleaned.columns
    assert cleaned['Traffic Situation'].isin(['Low', 'Normal', 'Heavy', 'High']).all()

    result = predict_traffic({
        'Time': '08:30',
        'Date': 10,
        'Day of the week': 'Monday',
        'CarCount': 120,
        'BikeCount': 200,
        'BusCount': 25,
        'TruckCount': 15,
    })
    assert 'predicted_class' in result
    assert 'confidence' in result
    assert 'risk_level' in result


def test_training_metrics_expose_split_audit():
    results = train_models()
    best_metrics = results['best_metrics']

    assert best_metrics['train_samples'] > 0
    assert best_metrics['test_samples'] > 0
    assert best_metrics['train_test_separated'] is True
