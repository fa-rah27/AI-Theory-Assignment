
import numpy as np
import matplotlib.pyplot as plt

# Training data
X = np.array([1, 2])
Y = np.array([0, 1])

# Testing data
X_test = np.array([3])
Y_test = np.array([1])

# Initial values
w = 0.1
b = -1
lr = 0.01

loss_list = []

# Training
for epoch in range(2):

    # Forward pass
    z = w * X + b
    y_pred = 1 / (1 + np.exp(-z))

    # Calculate loss
    loss = -np.mean(
        Y * np.log(y_pred) +
        (1 - Y) * np.log(1 - y_pred)
    )

    loss_list.append(loss)

    # Calculate gradients
    dw = np.mean((y_pred - Y) * X)
    db = np.mean(y_pred - Y)

    # Update weight and bias
    w = w - lr * dw
    b = b - lr * db

    print("Epoch:", epoch + 1)
    print("Loss:", loss)
    print("Weight:", w)
    print("Bias:", b)
    print("----------------")

# Testing
z_test = w * X_test + b
test_pred = 1 / (1 + np.exp(-z_test))

predicted_class = (test_pred >= 0.5).astype(int)

print("Testing Probability:", test_pred)
print("Predicted Class:", predicted_class)
print("Actual Class:", Y_test)

# Loss graph
plt.plot(loss_list)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Logistic Regression Loss")
plt.show()
