
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_student_data.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# 1. Load cleaned dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Define input features
features = [
    "studytime",
    "failures",
    "absences",
    "health",
    "G1",
    "G2"
]

# 3. Define target variable
target = "G3"

X = df[features]
y = df[target]

print("\nInput features:", features)
print("Target variable:", target)

# 4. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n===== DATASET SPLIT =====")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Initialize Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# 6. Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model trained successfully!")

# 7. Save trained model
MODEL_PATH = MODEL_DIR / "student_model.pkl"

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Model location:", MODEL_PATH)

# 8. Save testing dataset for evaluation
test_data = X_test.copy()
test_data["G3"] = y_test

test_data.to_csv(
    BASE_DIR / "data" / "test_data.csv",
    index=False
)

# 9. Save training dataset
train_data = X_train.copy()
train_data["G3"] = y_train

train_data.to_csv(
    BASE_DIR / "data" / "train_data.csv",
    index=False
)

# 10. Display feature importance
print("\n===== FEATURE IMPORTANCE =====")

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.to_string(index=False))

# Save feature importance
importance_df.to_csv(
    MODEL_DIR / "feature_importance.csv",
    index=False
)

print("\n===== MODEL TRAINING COMPLETED =====")
