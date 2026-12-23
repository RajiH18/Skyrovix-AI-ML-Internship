
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_student_data.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# Correlation analysis
print("\n===== CORRELATION WITH FINAL GRADE =====")
print(df.corr()["G3"].sort_values(ascending=False))

# Visualization theme
sns.set_theme(style="whitegrid")

# Save graphs
def save_graph(filename):
    plt.tight_layout()
    plt.savefig(REPORT_DIR / filename, dpi=300)
    plt.close()
    print(f"Graph saved: {filename}")


# 1. Final grade distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="G3", bins=21, kde=True)
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade (0-20)")
plt.ylabel("Number of Students")
save_graph("01_grade_distribution.png")


# 2. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)
plt.title("Feature Correlation Heatmap")
save_graph("02_correlation_heatmap.png")


# 3. Study time vs final grade
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="studytime", y="G3")
plt.title("Study Time vs Final Grade")
plt.xlabel("Weekly Study Time Category")
plt.ylabel("Final Grade")
save_graph("03_studytime_vs_grade.png")


# 4. Absences vs final grade
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="absences", y="G3", alpha=0.6)
plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")
save_graph("04_absences_vs_grade.png")


# 5. Previous failures vs final grade
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="failures", y="G3")
plt.title("Previous Failures vs Final Grade")
plt.xlabel("Number of Previous Failures")
plt.ylabel("Final Grade")
save_graph("05_failures_vs_grade.png")


# 6. Second-period grade vs final grade
plt.figure(figsize=(9, 5))
sns.regplot(
    data=df,
    x="G2",
    y="G3",
    scatter_kws={"alpha": 0.5}
)
plt.title("Second-Period Grade vs Final Grade")
plt.xlabel("Second-Period Grade (G2)")
plt.ylabel("Final Grade (G3)")
save_graph("06_previous_grade_vs_final.png")


print("\n===== EDA COMPLETED SUCCESSFULLY =====")
print("All graphs saved in:", REPORT_DIR)
