
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("CSC4101_Assignment/Titanic-Dataset/train.csv")

# Preprocessing
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Select Five Features
X = df[["Pclass", "Sex", "Age", "Fare", "FamilySize"]].values
Y = df["Survived"].values

# Select Same Records as Part C
np.random.seed(42)
indices = np.random.choice(len(X), 110, replace=False)
X = X[indices]
Y = Y[indices]

# Training and Testing Split
X_train = X[:100]
X_test = X[100:]
Y_train = Y[:100]
Y_test = Y[100:]

# Feature Scaling
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# Convert into Tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.float32)

# =================================
# TENSOR OPERATIONS
# =================================

sample = torch.tensor([1, 2, 3], dtype=torch.float32)

# 1. unsqueeze()
print("\n1. Unsqueeze:")
print(sample.unsqueeze(0))

# 2. squeeze()
print("\n2. Squeeze:")
print(sample.unsqueeze(0).squeeze())

# 3. tolist()
print("\n3. To List:")
print(sample.tolist())

# 4. detach()
print("\n4. Detach:")
tensor = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
print(tensor.detach())

# 5. view()
print("\n5. View:")
print(sample.view(3, 1))

# 6. clone()
print("\n6. Clone:")
copied_tensor = sample.clone()
print(copied_tensor)

# 7. reshape()
print("\n7. Reshape:")
print(sample.reshape(1, 3))

# 8. to()
print("\n8. To:")
print(sample.to(torch.float64))
print("Data Type:", sample.to(torch.float64).dtype)

# =================================
# CREATE MODEL
# =================================

model = torch.nn.Linear(5, 1)

# Initialize Weight and Bias with Zero
with torch.no_grad():
    model.weight.zero_()
    model.bias.zero_()

# Loss and Optimizer
loss_function = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

loss_list = []

# Training
for epoch in range(10):

    output = model(X_train)
    loss = loss_function(output, Y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_list.append(loss.item())

    print("Epoch:", epoch + 1, "Loss:", loss.item())

# Testing
with torch.no_grad():
    output = model(X_test)
    probability = torch.sigmoid(output).squeeze()
    predictions = (probability >= 0.5).int()

# Evaluation
actual = Y_test.numpy()
predicted = predictions.numpy()

accuracy = np.mean(actual == predicted)

tp = np.sum((predicted == 1) & (actual == 1))
tn = np.sum((predicted == 0) & (actual == 0))
fp = np.sum((predicted == 1) & (actual == 0))
fn = np.sum((predicted == 0) & (actual == 1))

precision = tp / (tp + fp + 1e-8)
recall = tp / (tp + fn + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)

print("\nActual:", actual)
print("Predicted:", predicted)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("Confusion Matrix:")
print([[tn, fp], [fn, tp]])

# Loss Graph
plt.plot(range(1, 11), loss_list, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PyTorch Logistic Regression")
plt.show()
