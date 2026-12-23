
import sys
import pytest
import joblib
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app import app

MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"

FEATURES = [
    "studytime",
    "failures",
    "absences",
    "health",
    "G1",
    "G2"
]

SAMPLE_INPUT = {
    "studytime": 3,
    "failures": 0,
    "absences": 4,
    "health": 4,
    "G1": 14,
    "G2": 16
}


# Flask test client
@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


# Test 1: Model file exists
def test_model_exists():
    assert MODEL_PATH.exists()


# Test 2: Model loads successfully
def test_model_loading():
    model = joblib.load(MODEL_PATH)
    assert hasattr(model, "predict")


# Test 3: Model feature count
def test_model_features():
    model = joblib.load(MODEL_PATH)

    assert model.n_features_in_ == 6
    assert list(model.feature_names_in_) == FEATURES


# Test 4: Model prediction range
def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    input_data = pd.DataFrame(
        [SAMPLE_INPUT],
        columns=FEATURES
    )

    prediction = model.predict(input_data)[0]

    assert 0 <= prediction <= 20


# Test 5: Dashboard page
def test_home_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"Student Intelligence System" in response.data


# Test 6: Health check API
def test_health_api(client):
    response = client.get("/health")
    data = response.get_json()

    assert response.status_code == 200
    assert data["status"] == "running"
    assert data["model_loaded"] is True


# Test 7: Evaluation metrics API
def test_metrics_api(client):
    response = client.get("/metrics")
    data = response.get_json()

    assert response.status_code == 200
    assert "r2" in data
    assert "mae" in data
    assert "rmse" in data
    assert "cv_mean_r2" in data

    assert data["r2"] <= 1
    assert data["mae"] >= 0
    assert data["rmse"] >= 0


# Test 8: Feature importance API
def test_feature_importance(client):
    response = client.get("/feature-importance")
    data = response.get_json()

    assert response.status_code == 200
    assert len(data) == 6

    total = sum(
        item["importance"] for item in data
    )

    assert total == pytest.approx(100, abs=0.1)


# Test 9: Valid prediction API
def test_valid_prediction(client):
    response = client.post(
        "/predict",
        json=SAMPLE_INPUT
    )

    data = response.get_json()

    assert response.status_code == 200
    assert data["success"] is True
    assert 0 <= data["predicted_grade"] <= 20
    assert 0 <= data["predicted_percentage"] <= 100


# Test 10: Missing input feature
def test_missing_feature(client):
    invalid_data = SAMPLE_INPUT.copy()
    del invalid_data["G2"]

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 400
    assert response.get_json()["success"] is False


# Test 11: Invalid input ranges
@pytest.mark.parametrize(
    "feature,value",
    [
        ("studytime", 5),
        ("failures", -1),
        ("absences", -5),
        ("health", 6),
        ("G1", 25),
        ("G2", -2),
        ("absences", 2.5),
        ("G1", "invalid"),
        ("G2", "NaN")
    ]
)
def test_invalid_inputs(client, feature, value):
    invalid_data = SAMPLE_INPUT.copy()
    invalid_data[feature] = value

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 400
    assert response.get_json()["success"] is False


# Test 12: Empty input
def test_empty_input(client):
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 400


# Test 13: Recommendations
def test_recommendations(client):
    response = client.post(
        "/predict",
        json=SAMPLE_INPUT
    )

    data = response.get_json()

    assert isinstance(data["recommendations"], list)
    assert len(data["recommendations"]) > 0


# Test 14: Consistent predictions
def test_prediction_consistency(client):
    first = client.post(
        "/predict",
        json=SAMPLE_INPUT
    ).get_json()

    second = client.post(
        "/predict",
        json=SAMPLE_INPUT
    ).get_json()

    assert first["success"] is True
    assert second["success"] is True

    assert (
        first["predicted_grade"]
        == second["predicted_grade"]
    )
