# Neural Network from Scratch

A neural network built from scratch in NumPy. I first followed a tutorial to build a small network, then extended the same ideas to classify MNIST handwritten digits with matrices, mini-batches and a hand-written backward pass.

## Results

| Metric | Value |
|---|---|
| **Final test accuracy** | **96.10%** (10,000 test images) |
| Training loss, before training | 2.4588 (first 1,000 training images) |
| Training loss, after 20 epochs | 0.1237 (all 60,000 training images) |
| Training time | 10.1 seconds (NumPy, CPU) |

How it trained:

| Epoch | Training loss | Test accuracy |
|---|---|---|
| 1 | 0.4224 | 89.52% |
| 5 | 0.2472 | 93.20% |
| 10 | 0.1832 | 94.63% |
| 20 | 0.1237 | 96.10% |

Settings: learning rate 0.1, batch size 64, 20 epochs, 64 hidden neurons, random seed 0. This is a single run, and accuracy and loss were still improving at epoch 20.

## What's in this repo

| File | What it is |
|---|---|
| `neuron.py`, `networkFF.py`, `MSELoss`, `CompleteNN.py` | The tutorial steps: a single neuron, a feedforward network, the loss function, and the complete network with training |
| `mnist_numpy.py` | **My extension to MNIST** (data loading, weight initialization, forward pass, cross-entropy loss, backward pass, mini-batch training and accuracy) |
| `notes-completed.pdf` | My notes |

## The MNIST network

- **Input:** 784 values (each 28x28 image flattened, pixels scaled to 0-1)
- **Hidden layer:** 64 sigmoid neurons
- **Output layer:** 10 softmax neurons, one per digit
- **Loss:** cross-entropy
- **Training:** mini-batch gradient descent on data shuffled every epoch

### How it works

1. **Forward pass:** `h = sigmoid(X @ W1 + b1)`, then `y_pred = softmax(h @ W2 + b2)`.
2. **Loss:** cross-entropy between the predicted probabilities and the one-hot true labels.
3. **Backward pass:** the chain rule applied layer by layer, starting from `y_pred - y_true` at the output.
4. **Update:** each weight takes a small step against its gradient: `W -= learning_rate * dW`.

## Limitations

- NumPy only, with no comparison against a framework such as PyTorch.
- One hidden layer, and the hyperparameters were not tuned.
- Results come from one run, so they will vary slightly with the random starting weights.

## How to run

```bash
git clone https://github.com/maayav/neural-network-from-scratch.git
cd neural-network-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy scikit-learn
python mnist_numpy.py
```

The first run downloads MNIST, so it needs an internet connection.

## What I learned

- How backpropagation sends the error backwards from the loss to every weight.
- Why softmax with cross-entropy gives a simple gradient at the output layer (`y_pred - y_true`).
- How writing the network with matrix operations lets it process whole batches at once, instead of looping over single examples.

## Credits

The tutorial files follow Victor Zhou's [Machine Learning for Beginners: An Introduction to Neural Networks](https://victorzhou.com/blog/intro-to-neural-networks/). The MNIST extension is my own work.