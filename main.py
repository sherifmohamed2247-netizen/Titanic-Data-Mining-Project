# ==========================================
# TITANIC DATA MINING & MACHINE LEARNING
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("=" * 50)
print("TITANIC DATA MINING PROJECT")
print("=" * 50)

df = pd.read_csv("titanic.csv")

print("\nDATASET LOADED SUCCESSFULLY")
print("Shape:", df.shape)

# ==========================================
# 2. DATA UNDERSTANDING
# ==========================================

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATASET INFORMATION:")
df.info()

print("\nSTATISTICAL SUMMARY:")
print(df.describe())

print("\nMISSING VALUES:")
print(df.isnull().sum())

# ==========================================
# 3. DATA PREPROCESSING
# ==========================================

print("\nDATA PREPROCESSING STARTED")

# Remove duplicate rows
df = df.drop_duplicates()

# Select useful features
features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

target = "Survived"

X = df[features]
y = df[target]

# Separate numerical and categorical columns
numerical_features = [
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Pclass"
]

categorical_features = [
    "Sex",
    "Embarked"
]

# Numerical preprocessing
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

print("Missing values will be handled automatically.")
print("Numerical values: Median Imputation + Scaling")
print("Categorical values: Mode Imputation + Encoding")

# ==========================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

os.makedirs("plots", exist_ok=True)

sns.set_theme(style="whitegrid")

# Plot 1: Survival Count
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Survived")
plt.title("Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.savefig("plots/1_survival_count.png")
plt.close()

# Plot 2: Age Distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="Age", bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("plots/2_age_distribution.png")
plt.close()

# Plot 3: Age vs Fare Scatter Plot
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="Age",
    y="Fare",
    hue="Survived",
    alpha=0.7
)
plt.title("Age vs Fare")
plt.savefig("plots/3_scatter_plot.png")
plt.close()

# Plot 4: Age Box Plot
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Survived", y="Age")
plt.title("Age Distribution by Survival")
plt.savefig("plots/4_box_plot.png")
plt.close()

# Plot 5: Survival by Gender
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.savefig("plots/5_gender_survival.png")
plt.close()

# Plot 6: Correlation Heatmap
plt.figure(figsize=(9, 6))
correlation = df.select_dtypes(include=np.number).corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.savefig("plots/6_correlation_heatmap.png")
plt.close()

print("\n6 ANALYTICAL PLOTS SAVED IN plots FOLDER")

# ==========================================
# 5. DATA ANALYSIS
# ==========================================

print("\nDATA ANALYSIS RESULTS")

print("\nSurvival Distribution:")
print(df["Survived"].value_counts())

print("\nSurvival Percentage:")
print(df["Survived"].value_counts(normalize=True) * 100)

print("\nSurvival by Gender:")
print(pd.crosstab(df["Sex"], df["Survived"], normalize="index") * 100)

print("\nSurvival by Passenger Class:")
print(pd.crosstab(df["Pclass"], df["Survived"], normalize="index") * 100)

# ==========================================
# 6. MACHINE LEARNING
# ==========================================

print("\nMACHINE LEARNING STARTED")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Logistic Regression model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)

print("MODEL TRAINED SUCCESSFULLY")

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("=" * 40)

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Survived", "Survived"],
    yticklabels=["Not Survived", "Survived"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("plots/7_confusion_matrix.png")
plt.close()

# ==========================================
# 8. SAVE RESULTS
# ==========================================

# Save cleaned dataset
df.to_csv("cleaned_titanic.csv", index=False)

# Save model
import joblib
joblib.dump(model, "titanic_model.pkl")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
print("Cleaned dataset saved.")
print("Machine Learning model saved.")
print("All plots saved in plots folder.")

print("\nFINAL ACCURACY:", round(accuracy * 100, 2), "%")