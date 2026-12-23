
from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import json
import math
from pathlib import Path

app = Flask(__name__)

# File paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Load trained model
model = joblib.load(MODEL_DIR / "student_model.pkl")

# Load evaluation metrics
with open(
    MODEL_DIR / "metrics.json",
    "r",
    encoding="utf-8"
) as file:
    metrics = json.load(file)

# Model input features
FEATURES = [
    "studytime",
    "failures",
    "absences",
    "health",
    "G1",
    "G2"
]

FEATURE_NAMES = [
    "Weekly Study Time",
    "Previous Failures",
    "School Absences",
    "Health Rating",
    "First Period Grade",
    "Second Period Grade"
]

print("Model and evaluation metrics loaded successfully!")


# 1. Home page
@app.route("/")
def home():
    return render_template("dashboard.html")


# 2. Model evaluation metrics API
@app.route("/metrics", methods=["GET"])
def get_metrics():
    return jsonify(metrics)


# 3. Feature importance API
@app.route("/feature-importance", methods=["GET"])
def get_feature_importance():

    importance = [
        {
            "feature": name,
            "importance": round(float(value) * 100, 2)
        }
        for name, value in zip(
            FEATURE_NAMES,
            model.feature_importances_
        )
    ]

    return jsonify(importance)


# 4. Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            raise ValueError("Invalid JSON input.")

        # Receive and validate input values
        values = {}

        for feature in FEATURES:

            if feature not in data:
                raise ValueError(
                    f"Missing feature: {feature}"
                )

            value = float(data[feature])

            if not math.isfinite(value):
                raise ValueError(
                    f"Invalid value for {feature}"
                )

            values[feature] = value

        studytime = values["studytime"]
        failures = values["failures"]
        absences = values["absences"]
        health = values["health"]
        g1 = values["G1"]
        g2 = values["G2"]

        # Validate ranges
        if studytime not in [1, 2, 3, 4]:
            raise ValueError(
                "Study time must be between 1 and 4."
            )

        if failures not in [0, 1, 2, 3]:
            raise ValueError(
                "Failures must be between 0 and 3."
            )

        if absences < 0 or not absences.is_integer():
            raise ValueError(
                "Absences must be a non-negative integer."
            )

        if health not in [1, 2, 3, 4, 5]:
            raise ValueError(
                "Health rating must be between 1 and 5."
            )

        if not (
            0 <= g1 <= 20 and 0 <= g2 <= 20
            and g1.is_integer() and g2.is_integer()
        ):
            raise ValueError(
                "Grades must be integers between 0 and 20."
            )

        # Create model input
        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        # Predict final grade
        prediction = float(
            model.predict(input_data)[0]
        )

        prediction = max(0, min(20, prediction))

        # Convert grade into percentage
        percentage = (prediction / 20) * 100

        # Academic performance category
        if prediction >= 16:
            grade = "A"
            risk = "Low Risk"
            performance = "Excellent"

        elif prediction >= 14:
            grade = "B"
            risk = "Low Risk"
            performance = "Good"

        elif prediction >= 12:
            grade = "C"
            risk = "Moderate Risk"
            performance = "Average"

        elif prediction >= 10:
            grade = "D"
            risk = "Moderate Risk"
            performance = "Needs Improvement"

        else:
            grade = "F"
            risk = "High Risk"
            performance = "Academic At-Risk"

        # Generate academic recommendations
        recommendations = []

        if studytime < 3:
            recommendations.append(
                "Consider increasing weekly study time."
            )

        if absences > 5:
            recommendations.append(
                "Improve regular school attendance."
            )

        if failures > 0:
            recommendations.append(
                "Revise difficult subjects and seek academic support."
            )

        if g2 < 10:
            recommendations.append(
                "Focus on improving assessment performance."
            )

        if g2 < g1:
            recommendations.append(
                "Review topics where recent performance declined."
            )

        if health <= 2:
            recommendations.append(
                "Prioritize well-being and seek appropriate support."
            )

        if not recommendations:
            recommendations.append(
                "Maintain consistent study habits and academic progress."
            )

        # Return prediction results
        return jsonify({
            "success": True,
            "predicted_grade": round(prediction, 2),
            "predicted_percentage": round(percentage, 2),
            "grade": grade,
            "risk": risk,
            "performance": performance,
            "grade_change": round(prediction - g2, 2),
            "recommendations": recommendations
        })

    except (ValueError, TypeError) as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "success": False,
            "error": "An internal prediction error occurred."
        }), 500


# 5. Health check API
@app.route("/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "running",
        "model": "RandomForestRegressor",
        "model_loaded": True
    })


# Start Flask application
if __name__ == "__main__":
    app.run(debug=True, port=5000)
