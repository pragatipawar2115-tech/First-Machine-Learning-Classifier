import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("titanic_sample.csv")

print("\\n--- First 5 rows ---")
print(df.head())
print("\\n--- Data info ---")
df.info()
print("\\n--- Statistics ---")
print(df.describe())

# Missing values and duplicates
print("\\nMissing values before cleaning:")
print(df.isnull().sum())
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop_duplicates()
print("\\nMissing values after cleaning:")
print(df.isnull().sum())

# Grouping and aggregation
print("\\nSurvival by gender:")
print(df.groupby("Sex")["Survived"].mean().round(2))
print("\\nSurvival by passenger class:")
print(df.groupby("Pclass")["Survived"].mean().round(2) if "Pclass" in df.columns else "Sample file omits Pclass")

# Simple charts
df.groupby("Sex")["Survived"].mean().plot(kind="bar", title="Survival Rate by Gender")
plt.ylabel("Survival rate")
plt.tight_layout()
plt.savefig("survival_by_gender.png")
plt.show()

print("\\nEDA completed. Chart saved as survival_by_gender.png")
