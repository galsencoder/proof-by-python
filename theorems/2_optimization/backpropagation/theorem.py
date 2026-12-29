"""Backpropagation is the chain rule, multiplied in the cheap order."""
import numpy as np

TITLE = "Backpropagation"
TITLE_FR = "La rétropropagation"
NEEDS = []


def loss_and_gradient(weights, x):
    """Loss = half the squared norm of the last layer. Returns the gradient of every matrix."""
    layers = [x]
    for W in weights:
        layers.append(np.tanh(W @ layers[-1]))
    signal, gradients = layers[-1], []  # signal = d loss / d layer
    for W, before, after in zip(weights[::-1], layers[-2::-1], layers[:0:-1]):
        signal = signal * (1 - after**2)
        gradients.append(np.outer(signal, before))
        signal = W.T @ signal
    return 0.5 * layers[-1] @ layers[-1], gradients[::-1]


def check(rng):
    weights, x, h, worst = [rng.normal(size=(5, 5)) for _ in range(4)], rng.normal(size=5), 1e-6, 0
    gradients = loss_and_gradient(weights, x)[1]
    for W, G in zip(weights, gradients):
        for index in np.ndindex(W.shape):
            keep = W[index]
            W[index] = keep + h
            up = loss_and_gradient(weights, x)[0]
            W[index] = keep - h
            down = loss_and_gradient(weights, x)[0]
            W[index] = keep
            worst = max(worst, abs((up - down) / (2 * h) - G[index]))
    assert worst < 1e-8
    return f"100 partial derivatives match finite differences up to {worst:.0e}"


def breaks(rng):
    """f(x) = relu(x) - relu(-x) is just x, but the usual rule relu'(0) = 0 gives slope 0 at 0."""
    slope = lambda z: float(z > 0)
    backprop = slope(0.0) + slope(-0.0)  # d relu(x) - d relu(-x) at x = 0
    assert backprop == 0
    return "a kink: f(x) = x has slope 1, backprop answers 0 at x = 0"


def figure(ax, rng):
    n, depth = 1000, np.arange(1, 21)
    ax.semilogy(depth, (depth - 1) * n**3 + n**2, color="#b9b2a4", label="input to output: matrix × matrix")
    ax.semilogy(depth, depth * n**2, color="#ff6b0a", label="output to input: vector × matrix")
    ax.set_xlabel("number of layers, each 1,000 wide")
    ax.set_ylabel("multiplications")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(loc="center right")
