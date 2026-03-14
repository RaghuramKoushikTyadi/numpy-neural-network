# Neural Network from Scratch using NumPy

This project implements a **fully connected neural network from scratch using only NumPy**, without using deep learning frameworks like PyTorch, TensorFlow, or Keras.

The goal of this project is to understand the **core mechanics of neural networks**, including forward propagation, backpropagation, activation functions, and gradient descent.

---

## Project Motivation

Modern deep learning frameworks automate everything, but understanding what happens internally is important for building strong intuition in machine learning.

This project manually implements:

* Forward propagation
* Activation functions (ReLU, Sigmoid)
* Binary cross entropy loss
* Backpropagation
* Gradient descent optimization

---

## Neural Network Architecture

The network used in this project is a simple **2-layer feedforward neural network**.

```
Input Layer (2 features)
        ↓
Hidden Layer (3 neurons) — ReLU
        ↓
Output Layer (1 neuron) — Sigmoid
```

---

## Mathematical Formulation

### Hidden Layer

[
Z_1 = XW_1 + b_1
]

[
A_1 = ReLU(Z_1)
]

### Output Layer

[
Z_2 = A_1W_2 + b_2
]

[
A_2 = sigmoid(Z_2)
]

### Loss Function

Binary Cross Entropy:

[
L = -\frac{1}{m}\sum(y\log(A_2) + (1-y)\log(1-A_2))
]

---

## Backpropagation

Gradients are computed using the chain rule.

Output layer gradients:

```
dZ2 = A2 - y
dW2 = (1/m) * A1.T · dZ2
db2 = (1/m) * sum(dZ2)
```

Hidden layer gradients:

```
dA1 = dZ2 · W2.T
dZ1 = dA1 * ReLU'(Z1)

dW1 = (1/m) * X.T · dZ1
db1 = (1/m) * sum(dZ1)
```

Weights are updated using gradient descent:

```
W = W - learning_rate * gradient
```

---

## Dataset

The model is trained on a simple **OR gate dataset**:

| x1 | x2 | y |
| -- | -- | - |
| 0  | 0  | 0 |
| 0  | 1  | 1 |
| 1  | 0  | 1 |
| 1  | 1  | 1 |

---

## Example Training Output

```
Loss: 0.484
Loss: 0.016
Loss: 0.007
Loss: 0.004
Loss: 0.003
...
```

Predictions after training:

```
[[0.0046]
 [0.9997]
 [0.9997]
 [1.0000]]
```

These correspond to the correct OR gate outputs.

---

## Project Structure

```
neural-network-from-scratch-numpy
│
├── numpy_neural_network.py
└── README.md
```

---

## Requirements

```
numpy
```

Install dependencies:

```
pip install numpy
```

---

## Running the Project

```
python numpy_neural_network.py
```

---

## Key Concepts Demonstrated

* Matrix-based neural network implementation
* Nonlinear activation functions
* Gradient-based learning
* Backpropagation from first principles

---

## Future Improvements

Possible extensions to this project:

* Train the network on **XOR problem**
* Implement **multiple hidden layers**
* Convert the model into an **object-oriented neural network class**
* Train on real datasets like **MNIST**
* Add **training visualizations using Streamlit**

---

## Author

**Raghuram Koushik Tyadi**

GitHub:
https://github.com/RaghuramKoushikTyadi
