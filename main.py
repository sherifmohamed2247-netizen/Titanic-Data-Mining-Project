# ==========================================
# TITANIC DATA MINING & MACHINE LEARNING
# ==========================================

# 1. Import Libraries

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Create folder for plots
if not os.path.exists("plots"):
    os.makedirs("plots")


# ==========================================
# 2. Load Dataset
# ==========================================

df = pd.read_csv("titanic.csv")

print("\n========== DATASET ==========")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nDataset Shape:")
print(df.shape)


# ==========================================
# 3. Data Exploration
# ==========================================

print("\n========== DATA EXPLORATION ==========")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

print("\nShape After Removing Duplicates:")
print(df.shape)


# ==========================================
# 4. Data Cleaning
# ==========================================

print("\n========== DATA CLEANING ==========")

# Fill missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Fill missing Fare values with median
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# ==========================================
# 5. Data Analysis
# ==========================================

print("\n========== DATA ANALYSIS ==========")

# Survival Count
survival_count = df["Survived"].value_counts()

print("\nSurvival Count:")
print(survival_count)

print("\nSurvival Percentage:")
print(df["Survived"].value_counts(normalize=True) * 100)


# Survival According to Gender
gender_survival = df.groupby("Sex")["Survived"].mean() * 100

print("\nSurvival Rate by Gender:")
print(gender_survival)


# Survival According to Passenger Class
class_survival = df.groupby("Pclass")["Survived"].mean() * 100

print("\nSurvival Rate by Passenger Class:")
print(class_survival)


# ==========================================
# 6. Data Visualization
# ==========================================

print("\n========== DATA VISUALIZATION ==========")


# Plot 1: Survival Count

plt.figure(figsize=(7, 5))

survival_count.plot(kind="bar")

plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("plots/1_survival_count.png")
plt.close()


# Plot 2: Age Distribution (Histogram)

plt.figure(figsize=(7, 5))

plt.hist(df["Age"], bins=20, edgecolor="black")

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("plots/2_age_distribution.png")
plt.close()


# Plot 3: Scatter Plot (Age vs Fare)

plt.figure(figsize=(7, 5))

plt.scatter(
    df["Age"],
    df["Fare"],
    c=df["Survived"],
    alpha=0.5
)

plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")

plt.colorbar(label="Survived")

plt.tight_layout()
plt.savefig("plots/3_scatter_plot.png")
plt.close()


# Plot 4: Box Plot (Fare)

plt.figure(figsize=(7, 5))

plt.boxplot(df["Fare"])

plt.title("Fare Box Plot")
plt.ylabel("Fare")

plt.tight_layout()
plt.savefig("plots/4_box_plot.png")
plt.close()


# Plot 5: Survival According to Gender

plt.figure(figsize=(7, 5))

gender_survival.plot(kind="bar")

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Percentage")

plt.tight_layout()
plt.savefig("plots/5_gender_survival.png")
plt.close()


# Plot 6: Correlation Heatmap

plt.figure(figsize=(8, 6))

correlation = df.select_dtypes(
    include=["number"]
).corr()

plt.imshow(correlation, cmap="coolwarm")

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("plots/6_correlation_heatmap.png")
plt.close()


# ==========================================
# 7. Outlier Detection Using IQR
# ==========================================

print("\n========== OUTLIER DETECTION ==========")

# Select Fare column
fare_data = df["Fare"]

# Calculate Q1 and Q3
Q1 = fare_data.quantile(0.25)
Q3 = fare_data.quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

# Calculate Limits
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nQ1 =", Q1)
print("Q3 =", Q3)
print("IQR =", IQR)

print("Lower Limit =", lower_limit)
print("Upper Limit =", upper_limit)

# Find Outliers
outliers = fare_data[
    (fare_data < lower_limit) |
    (fare_data > upper_limit)
]

print("\nNumber of Outliers:")
print(len(outliers))

print("\nOutlier Values:")
print(outliers)


# ==========================================
# 8. Prepare Data for Machine Learning
# ==========================================

print("\n========== MACHINE LEARNING ==========")

# Select Features
X = df[
    [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked"
    ]
]

# Select Target
y = df["Survived"]


# Convert Categorical Data into Numeric Data
X = pd.get_dummies(
    X,
    columns=["Sex", "Embarked"],
    drop_first=True,
    dtype=int
)

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())


# ==========================================
# 9. Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


# ==========================================
# 10. Train Machine Learning Model
# ==========================================

model = GaussianNB()

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")


# ==========================================
# 11. Make Predictions
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 12. Model Evaluation
# ==========================================

print("\n========== MODEL EVALUATION ==========")

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")


# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 13. Confusion Matrix Visualization
# ==========================================

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.xticks([0, 1], ["Not Survived", "Survived"])
plt.yticks([0, 1], ["Not Survived", "Survived"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()

plt.tight_layout()
plt.savefig("plots/7_confusion_matrix.png")
plt.close()


# ==========================================
# 14. Save Cleaned Dataset
# ==========================================

df.to_csv("cleaned_titanic.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")


# ==========================================
# 15. Save Machine Learning Model
# ==========================================

import pickle

with open("titanic_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nMachine Learning Model Saved Successfully!")


# ==========================================
# PROJECT COMPLETED
# ==========================================

print("\n===================================")
print("TITANIC PROJECT COMPLETED")
print("===================================")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("All Plots Saved in plots Folder")
