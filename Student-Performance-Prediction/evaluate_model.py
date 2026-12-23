
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import cross_val_score

# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# 1. Load trained model
model = joblib.load(MODEL_DIR / "student_model.pkl")

print("Model loaded successfully!")

# 2. Load training and testing datasets
train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

# 3. Define features and target
features = [
    "studytime",
    "failures",
    "absences",
    "health",
    "G1",
    "G2"
]

X_train = train_df[features]
y_train = train_df["G3"]

X_test = test_df[features]
y_test = test_df["G3"]

# 4. Make predictions
y_pred = model.predict(X_test)

# 5. Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# 6. Cross-validation on training data
cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

print("\n===== CROSS VALIDATION =====")
print("Fold scores:", cv_scores)
print(f"Mean CV R2: {cv_scores.mean():.4f}")
print(f"Standard deviation: {cv_scores.std():.4f}")

# 7. Compare with simple G2 baseline
baseline_mae = mean_absolute_error(
    y_test, X_test["G2"]
)

baseline_r2 = r2_score(
    y_test, X_test["G2"]
)

print("\n===== BASELINE COMPARISON =====")
print(f"Baseline MAE: {baseline_mae:.4f}")
print(f"Baseline R2 : {baseline_r2:.4f}")

# 8. Save evaluation metrics
metrics = {
    "model": "RandomForestRegressor",
    "dataset_size": len(train_df) + len(test_df),
    "training_samples": len(train_df),
    "testing_samples": len(test_df),
    "mae": float(mae),
    "mse": float(mse),
    "rmse": float(rmse),
    "r2": float(r2),
    "cv_mean_r2": float(cv_scores.mean()),
    "cv_std_r2": float(cv_scores.std()),
    "baseline_mae": float(baseline_mae),
    "baseline_r2": float(baseline_r2)
}

with open(
    MODEL_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

print("\nEvaluation metrics saved!")

# 9. Save actual and predicted results
results = pd.DataFrame({
    "Actual_Grade": y_test,
    "Predicted_Grade": y_pred,
    "Absolute_Error": np.abs(y_test - y_pred)
})

results.to_csv(
    REPORT_DIR / "prediction_results.csv",
    index=False
)

# Visualization theme
sns.set_theme(style="whitegrid")

# 10. Actual vs Predicted graph
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7,
    color="royalblue"
)

plt.plot(
    [0, 20],
    [0, 20],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Grade")
plt.ylabel("Predicted Grade")
plt.title("Actual vs Predicted Student Grades")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "07_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# 11. Residual error distribution
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))

sns.histplot(
    residuals,
    bins=20,
    kde=True
)

plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Residual Error Distribution")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "08_residual_distribution.png",
    dpi=300
)

plt.close()

# 12. Feature importance graph
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature",
    color="royalblue"
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "09_feature_importance.png",
    dpi=300
)

plt.close()

print("\n===== EVALUATION COMPLETED =====")
print("Metrics saved in models/metrics.json")
print("Graphs and prediction results saved in reports/")
