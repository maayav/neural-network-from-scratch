"""Neural network from scratch on MNIST, NumPy only.

Network: 784 inputs -> 64 hidden neurons (sigmoid) -> 10 outputs (softmax).
"""
import time
import numpy as np
from sklearn.datasets import fetch_openml


# Step 1: load and prepare the data
def load_data():
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    data = mnist.data / 255.0                 # shape (70000, 784), pixels scaled to 0-1
    labels = mnist.target.astype(int)         # shape (70000,), digits 0-9
    train_data, test_data = data[:60000], data[60000:]
    train_labels, test_labels = labels[:60000], labels[60000:]
    all_y_trues_train = np.eye(10)[train_labels]  # one-hot labels, shape (60000, 10)
    all_y_trues_test = np.eye(10)[test_labels]
    return train_data, all_y_trues_train, train_labels, test_data, all_y_trues_test, test_labels


# Step 2: initialize the weights
def init_params(n_input=784, n_hidden=64, n_output=10, seed=0):
    rng = np.random.default_rng(seed)
    # Small random weights break the symmetry between neurons.
    # Dividing by sqrt(n_in) keeps the starting values small.
    W1 = rng.normal(0, 1 / np.sqrt(n_input), (n_input, n_hidden))
    b1 = np.zeros((1, n_hidden))
    W2 = rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_output))
    b2 = np.zeros((1, n_output))
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


# Step 3: forward pass
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def deriv_sigmoid(h):
    return h * (1 - h)


def softmax(x):
    x_shifted = x - x.max(axis=1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def feedforward(x, params):
    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]

    sum_h = x @ W1 + b1
    h = sigmoid(sum_h)
    sum_o = h @ W2 + b2
    y_pred = softmax(sum_o)
    return (h, y_pred)


# Step 4: loss function
def cross_entropy_loss(y_true, y_pred):
    loss = -np.sum(y_true * np.log(y_pred + 1e-12), axis=1)
    return np.mean(loss)


# Step 5: backward pass
def backward(x, y_true, h, y_pred, params):
    num_samples = x.shape[0]
    W2 = params["W2"]

    # Output layer gradients
    d_L_d_sum_o = (y_pred - y_true) / num_samples
    d_L_d_W2 = h.T @ d_L_d_sum_o
    d_L_d_b2 = np.sum(d_L_d_sum_o, axis=0, keepdims=True)

    # Hidden layer gradients
    d_L_d_h = d_L_d_sum_o @ W2.T
    d_L_d_sum_h = d_L_d_h * deriv_sigmoid(h)
    d_L_d_W1 = x.T @ d_L_d_sum_h
    d_L_d_b1 = np.sum(d_L_d_sum_h, axis=0, keepdims=True)

    return {
        "d_L_d_W1": d_L_d_W1,
        "d_L_d_b1": d_L_d_b1,
        "d_L_d_W2": d_L_d_W2,
        "d_L_d_b2": d_L_d_b2,
    }


def accuracy(x, true_digits, params):
    _, y_pred = feedforward(x, params)
    predicted_digits = np.argmax(y_pred, axis=1)
    return np.mean(predicted_digits == true_digits)


def train(X_train, Y_train, X_test, y_test, params, learning_rate=0.1, epochs=20, batch_size=64, seed=0):
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    start = time.time()

    for epoch in range(epochs):
        order = rng.permutation(n)
        X_shuf = X_train[order]
        Y_shuf = Y_train[order]

        for i in range(0, n, batch_size):
            xb = X_shuf[i:i + batch_size]
            yb = Y_shuf[i:i + batch_size]

            h, y_pred = feedforward(xb, params)
            grads = backward(xb, yb, h, y_pred, params)

            params["W1"] -= learning_rate * grads["d_L_d_W1"]
            params["b1"] -= learning_rate * grads["d_L_d_b1"]
            params["W2"] -= learning_rate * grads["d_L_d_W2"]
            params["b2"] -= learning_rate * grads["d_L_d_b2"]

        _, train_pred = feedforward(X_train, params)
        loss = cross_entropy_loss(Y_train, train_pred)
        acc = accuracy(X_test, y_test, params)
        print(f"epoch {epoch + 1}/{epochs}  loss {loss:.4f}  test accuracy {acc:.4f}")

    print(f"training time : {time.time() - start:.1f} s")
    return params


if __name__ == "__main__":
    train_data, all_y_trues_train, train_labels, test_data, all_y_trues_test, test_labels = load_data()
    print("train_data:", train_data.shape, " expected (60000, 784)")
    print("all_y_trues_train:", all_y_trues_train.shape, " expected (60000, 10)")

    params = init_params()
    for name, value in params.items():
        print(name, value.shape)

    # Checks for steps 3 and 4:
    h, y_pred = feedforward(train_data[:5], params)
    print("h:", h.shape, " expected (5, 64)")
    print("y_pred:", y_pred.shape, " expected (5, 10)")
    print("each row of y_pred sums to:", y_pred.sum(axis=1), " expected all 1.0")

    h, y_pred = feedforward(train_data[:1000], params)
    print("initial loss:", cross_entropy_loss(all_y_trues_train[:1000], y_pred), " expected about 2.3")

    params = train(train_data, all_y_trues_train, test_data, test_labels, params)
