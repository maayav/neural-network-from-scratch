"""Neural network from scratch on MNIST, NumPy only.

Network: 784 inputs -> 64 hidden neurons (sigmoid) -> 10 outputs (softmax).

Today:    Steps 1-4 (data, weights, forward pass, loss).  Fill in the TODOs below.
Tomorrow: Steps 5-7 (backward pass, mini-batch training, test accuracy).
"""
import time
import numpy as np
from sklearn.datasets import fetch_openml


# ---------------------------------------------------------------------------
# Step 1: load and prepare the data (done for you)
# ---------------------------------------------------------------------------
def load_data():
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data / 255.0                 # shape (70000, 784), pixels scaled to 0-1
    y = mnist.target.astype(int)           # shape (70000,), digits 0-9
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    Y_train = np.eye(10)[y_train]          # one-hot labels, shape (60000, 10)
    Y_test = np.eye(10)[y_test]
    return X_train, Y_train, y_train, X_test, Y_test, y_test


# ---------------------------------------------------------------------------
# Step 2: initialize the weights (done for you)
# ---------------------------------------------------------------------------
def init_params(n_input=784, n_hidden=64, n_output=10, seed=0):
    rng = np.random.default_rng(seed)
    # Small random weights break the symmetry between neurons.
    # Dividing by sqrt(n_in) keeps the starting values small.
    W1 = rng.normal(0, 1 / np.sqrt(n_input), (n_input, n_hidden))
    b1 = np.zeros((1, n_hidden))
    W2 = rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_output))
    b2 = np.zeros((1, n_output))
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


# ---------------------------------------------------------------------------
# Step 3: forward pass (YOUR TURN)
# ---------------------------------------------------------------------------
def sigmoid(z):
    # TODO: same function as in the tutorial, but it must work on a whole
    # NumPy array at once (no loops). Formula: 1 / (1 + e^(-z))
    raise NotImplementedError("TODO: sigmoid")


def softmax(z):
    # TODO: turn each row of z into probabilities that add up to 1.
    # Formula per row: e^z_i / sum_j(e^z_j)
    # Hint: subtract the row maximum from z first (z - z.max(axis=1, keepdims=True)).
    # It gives the same answer and avoids huge numbers overflowing.
    # Hint: use np.exp and np.sum with axis=1 and keepdims=True.
    raise NotImplementedError("TODO: softmax")


def forward(X, params):
    # TODO: Z1 = X @ W1 + b1
    #       A1 = sigmoid(Z1)
    #       Z2 = A1 @ W2 + b2
    #       A2 = softmax(Z2)
    # Return A1 and A2 (you will need A1 tomorrow for the backward pass).
    raise NotImplementedError("TODO: forward")


# ---------------------------------------------------------------------------
# Step 4: loss function (YOUR TURN)
# ---------------------------------------------------------------------------
def cross_entropy(A2, Y):
    # TODO: average over the batch of  -sum(Y * log(A2))  for each example.
    # Hint: add a tiny number like 1e-12 inside the log so log(0) never happens.
    raise NotImplementedError("TODO: cross_entropy")


# ---------------------------------------------------------------------------
# Steps 5-7 are for tomorrow:
#   backward(...)        compute the gradients
#   train(...)           mini-batch loop with W -= learning_rate * dW
#   accuracy(...)        test accuracy after every epoch (and time the run!)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    X_train, Y_train, y_train, X_test, Y_test, y_test = load_data()
    print("X_train:", X_train.shape, " expected (60000, 784)")
    print("Y_train:", Y_train.shape, " expected (60000, 10)")

    params = init_params()
    for name, value in params.items():
        print(name, value.shape)

    # Checks for steps 3 and 4 (these fail until you fill in the TODOs):
    A1, A2 = forward(X_train[:5], params)
    print("A1:", A1.shape, " expected (5, 64)")
    print("A2:", A2.shape, " expected (5, 10)")
    print("each row of A2 sums to:", A2.sum(axis=1), " expected all 1.0")

    A1, A2 = forward(X_train[:1000], params)
    print("initial loss:", cross_entropy(A2, Y_train[:1000]), " expected about 2.3")
