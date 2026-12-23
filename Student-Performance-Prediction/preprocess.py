
import pandas as pd
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "data" / "student-por.csv"
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_student_data.csv"

# 1. Load dataset
df = pd.read_csv(INPUT_PATH, sep=";")

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

# 2. Display dataset information
print("\n===== DATASET INFORMATION =====")
df.info()

# 3. Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 4. Remove duplicate records
print("\nDuplicate records:", df.duplicated().sum())
df = df.drop_duplicates()

# 5. Select required features
features = [
    "studytime",
    "failures",
    "absences",
    "health",
    "G1",
    "G2"
]

target = "G3"

df = df[features + [target]].copy()

# 6. Convert columns to numeric values
for column in df.columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# 7. Remove missing or invalid numeric values
df = df.dropna()

# 8. Validate feature ranges
df = df[
    df["studytime"].between(1, 4)
    & df["failures"].between(0, 3)
    & (df["absences"] >= 0)
    & df["health"].between(1, 5)
    & df["G1"].between(0, 20)
    & df["G2"].between(0, 20)
    & df["G3"].between(0, 20)
]

# 9. Reset index
df = df.reset_index(drop=True)

# 10. Separate features and target
X = df[features]
y = df[target]

print("\n===== FEATURES =====")
print(X.head())

print("\n===== TARGET =====")
print(y.head())

# 11. Statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# 12. Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\n===== PREPROCESSING COMPLETED =====")
print("Cleaned dataset shape:", df.shape)
print("Feature shape:", X.shape)
print("Target shape:", y.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("Cleaned dataset saved at:", OUTPUT_PATH)