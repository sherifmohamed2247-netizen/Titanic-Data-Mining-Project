import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans

os.makedirs("plots", exist_ok=True)

df = pd.read_csv("titanic.csv")

print("Dataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nDataset Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates().copy()

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = df[(df["Age"] >= 0) & (df["Age"] <= 100)]
df = df[df["Fare"] >= 0]

print("\nDataset After Cleaning:")
print(df.shape)

print("\nSurvival Count:")
print(df["Survived"].value_counts())

print("\nSurvival Percentage:")
print(df["Survived"].value_counts(normalize=True) * 100)

print("\nSurvival By Gender:")
print(df.groupby("Sex")["Survived"].mean())

print("\nSurvival By Passenger Class:")
print(df.groupby("Pclass")["Survived"].mean())

plt.figure()
df["Survived"].value_counts().plot(kind="bar")
plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Number of Passengers")
plt.savefig("plots/survival_count.png")
plt.close()

plt.figure()
plt.hist(df["Age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("plots/age_distribution.png")
plt.close()

plt.figure()
plt.scatter(df["Age"], df["Fare"], c=df["Survived"])
plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.savefig("plots/age_fare_scatter.png")
plt.close()

plt.figure()
df.boxplot(column="Fare")
plt.title("Fare Boxplot")
plt.savefig("plots/fare_boxplot.png")
plt.close()

plt.figure()
df.groupby("Sex")["Survived"].mean().plot(kind="bar")
plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate")
plt.savefig("plots/survival_by_gender.png")
plt.close()

numeric_data = df.select_dtypes(include=np.number)
correlation = numeric_data.corr()

plt.figure(figsize=(9, 7))
plt.imshow(correlation, cmap="coolwarm")
plt.colorbar()
plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=45)
plt.yticks(range(len(correlation.columns)), correlation.columns)

for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(j, i, round(correlation.iloc[i, j], 2),
                 ha="center", va="center")

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png")
plt.close()

max_sibsp = df["SibSp"].max()

print("\nNoise Detection:")
print("Maximum Siblings/Spouses:", max_sibsp)
print(df[df["SibSp"] == max_sibsp])

plt.figure()
plt.plot(df["SibSp"].values)
plt.title("Siblings and Spouses in Titanic Dataset")
plt.xlabel("Passenger")
plt.ylabel("SibSp")
plt.savefig("plots/noise_detection.png")
plt.close()

binning_data = sorted(df["Fare"].dropna().head(9).tolist())

print("\nBinning:")
print("Sorted Fare Values:", binning_data)

bin1 = binning_data[0:3]
bin2 = binning_data[3:6]
bin3 = binning_data[6:9]

bins = [bin1, bin2, bin3]

print("\nBin Mean:")
for b in bins:
    mean_value = round(sum(b) / len(b), 2)
    print(b, "->", [mean_value] * 3)

print("\nBin Median:")
for b in bins:
    median_value = b[1]
    print(b, "->", [median_value] * 3)

print("\nBin Boundaries:")
for b in bins:
    low = b[0]
    high = b[2]
    middle = b[1]

    if middle - low <= high - middle:
        new_middle = low
    else:
        new_middle = high

    print(b, "->", [low, new_middle, high])

regression_data = df[["Age", "Fare"]].head(100).sort_values("Age")

X_reg = regression_data[["Age"]]
y_reg = regression_data["Fare"]

regression_model = LinearRegression()
regression_model.fit(X_reg, y_reg)

predicted = regression_model.predict(X_reg)

plt.figure()
plt.scatter(X_reg, y_reg, label="Actual Fare")
plt.plot(X_reg, predicted, color="red", label="Regression Line")
plt.title("Age vs Fare Regression")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.legend()
plt.savefig("plots/regression.png")
plt.close()

cluster_data = df[["Pclass", "SibSp"]].head(100)

kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
labels = kmeans.fit_predict(cluster_data)

plt.figure()
plt.scatter(
    cluster_data["Pclass"],
    cluster_data["SibSp"],
    c=labels
)
plt.title("KMeans Clustering")
plt.xlabel("Passenger Class")
plt.ylabel("Siblings and Spouses")
plt.savefig("plots/kmeans_clustering.png")
plt.close()

outlier_data = df["Fare"].dropna()

plt.figure()
plt.boxplot(outlier_data)
plt.title("Fare Outlier Detection")
plt.savefig("plots/outlier_boxplot.png")
plt.close()

Q1 = outlier_data.quantile(0.25)
Q3 = outlier_data.quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nIQR Method:")
print("Q1 =", round(Q1, 2))
print("Q3 =", round(Q3, 2))
print("IQR =", round(IQR, 2))
print("Lower Limit =", round(lower_limit, 2))
print("Upper Limit =", round(upper_limit, 2))

outliers = outlier_data[
    (outlier_data < lower_limit) |
    (outlier_data > upper_limit)
]

print("\nNumber of Outliers:", len(outliers))
print(outliers)

features = df[
    ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
]

target = df["Survived"]

features = pd.get_dummies(
    features,
    columns=["Sex", "Embarked"],
    drop_first=True,
    dtype=int
)

X_train, X_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=42,
    stratify=target
)

model = GaussianNB()
model.fit(X_train, y_train)

train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

train_accuracy = accuracy_score(y_train, train_predictions)
test_accuracy = accuracy_score(y_test, test_predictions)

print("\nMachine Learning Results:")
print("Train Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

cm = confusion_matrix(y_test, test_predictions)

plt.figure()
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.savefig("plots/confusion_matrix.png")
plt.close()

df.to_csv("cleaned_titanic.csv", index=False)

import pickle

with open("titanic_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nConclusion:")
print("Data cleaning and analysis were completed.")
print("Noise detection and outlier detection were performed.")
print("Binning, Regression and Clustering were applied.")
print("A Gaussian Naive Bayes model was trained.")
print("Train Accuracy:", round(train_accuracy * 100, 2), "%")
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("The project predicts passenger survival using Titanic data.")

print("\nProject Completed Successfully!")