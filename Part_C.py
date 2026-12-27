
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("CSC4101_Assignment/Titanic-Dataset/train.csv")

# Preprocessing
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Select Five Features
X = df[["Pclass", "Sex", "Age", "Fare", "FamilySize"]].values
Y = df["Survived"].values

# Select 110 Records
np.random.seed(42)
indices = np.random.choice(len(X), 110, replace=False)

X = X[indices]
Y = Y[indices]

# Split Training and Testing Data
X_train = X[:100]
Y_train = Y[:100]

X_test = X[100:]
Y_test = Y[100:]

# Feature Scaling
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# Initial Values
w = np.zeros(5)
b = 0
lr = 0.01

loss_list = []

# Training
for epoch in range(10):

    # Forward Pass
    z = np.dot(X_train, w) + b
    y_pred = 1 / (1 + np.exp(-z))

    # Calculate Loss
    loss = -np.mean(
        Y_train * np.log(y_pred + 1e-8) +
        (1 - Y_train) * np.log(1 - y_pred + 1e-8)
    )

    loss_list.append(loss)

    # Calculate Gradients
    dw = np.dot(X_train.T, (y_pred - Y_train)) / len(Y_train)
    db = np.mean(y_pred - Y_train)

    # Update Parameters
    w = w - lr * dw
    b = b - lr * db

    print("Epoch:", epoch + 1, "Loss:", loss)

# Testing
z_test = np.dot(X_test, w) + b
test_prob = 1 / (1 + np.exp(-z_test))

y_pred = (test_prob >= 0.5).astype(int)

# Evaluation
accuracy = np.mean(y_pred == Y_test)

tp = np.sum((y_pred == 1) & (Y_test == 1))
tn = np.sum((y_pred == 0) & (Y_test == 0))
fp = np.sum((y_pred == 1) & (Y_test == 0))
fn = np.sum((y_pred == 0) & (Y_test == 1))

precision = tp / (tp + fp + 1e-8)
recall = tp / (tp + fn + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)

print("\nActual:", Y_test)
print("Predicted:", y_pred)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])

# Loss Graph
plt.plot(range(1, 11), loss_list, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("NumPy Logistic Regression")
plt.show()
