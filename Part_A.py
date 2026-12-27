import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("CSC4101_Assignment/Titanic-Dataset/train.csv")

print(df.head())


# A1: Pandas Practice

series = df["Age"]
print(series)

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df.drop("FamilySize", axis=1, inplace=True)

df.rename(columns={"Pclass": "PassengerClass"}, inplace=True)

print(df[df["Age"] > 30])

print(df.sort_values("Fare"))
print(df.sort_values("Fare", ascending=False))

print(df.loc[0:4, ["Name", "Age", "Sex"]])
print(df.iloc[0:5, 0:4])

with pd.ExcelWriter("Titanic.xlsx") as writer:
    df.to_excel(writer, sheet_name="Passengers", index=False)
    df.head(100).to_excel(writer, sheet_name="First100", index=False)
    df.describe().to_excel(writer, sheet_name="Statistics")

print(pd.read_excel("Titanic.xlsx", sheet_name=2))


# A2: Data Analytics and Visualization

sns.countplot(data=df, x="Survived")
plt.title("Survival Count")
plt.show()

sns.countplot(data=df, x="PassengerClass", hue="Survived")
plt.title("Survival by Class")
plt.show()

sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.show()

sns.countplot(data=df, x="Embarked")
plt.title("Passengers by Embarkation Port")
plt.show()

sns.countplot(data=df, x="PassengerClass")
plt.title("Passengers by Class")
plt.show()

print(df.groupby("Sex")["Survived"].mean())
print(df.groupby("PassengerClass")["Survived"].mean())


# A3: Data Preprocessing

print("Missing Values:")
print(df.isnull().sum())

print("Duplicates:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

df.drop(
    ["PassengerId", "Name", "Ticket", "Cabin"],
    axis=1,
    inplace=True
)

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

print("Dataset Information:")
print(df.info())

print("Outlier Information:")
print(df[["Age", "Fare"]].describe())

sns.boxplot(data=df[["Age", "Fare"]])
plt.title("Outlier Detection")
plt.show()

print("Correlation:")
print(df.corr(numeric_only=True))

print("Correlation with Survival:")
print(df.corr(numeric_only=True)["Survived"])

print("Five Selected Features:")
print(df[["PassengerClass", "Sex", "Age", "Fare", "FamilySize"]].head())

sns.scatterplot(data=df, x="Age", y="Fare", hue="Survived")
plt.title("Age vs Fare")
plt.show()
