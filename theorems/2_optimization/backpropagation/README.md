# Backpropagation

<!-- top -->
[Calculus and optimization](../../../README.md#calculus-and-optimization) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**The gradient of a deep network costs about as much as running it, thanks to the order of the products.**

## Statement

Let $`f = f_L \circ \dots \circ f_1`$ be a composition of differentiable maps on $`\mathbb{R}^n`$, followed by a scalar loss $`\ell`$. Let $`J_l`$ be the Jacobian of $`f_l`$ at the point reached during the forward pass, and $`g = \nabla \ell`$ at the output. Then

```math
\nabla (\ell \circ f)(x) = J_1^\top \big( J_2^\top \cdots (J_L^\top g) \big)
```

With dense Jacobians, computing in this order takes $`L n^2`$ multiplications. Building the full Jacobian $`J_L \cdots J_1`$ first takes $`(L-1) n^3`$, plus $`n^2`$ for the loss.

## Proof

**The formula.** By the chain rule, the Jacobian of $`f`$ at $`x`$ is $`J_L \cdots J_1`$. The derivative of $`\ell \circ f`$ is the row vector $`g^\top J_L \cdots J_1`$. Its transpose is $`J_1^\top \cdots J_L^\top g`$.

**The cost.** Matrix products are associative, so every order gives the same result. From the right, each step multiplies an $`n \times n`$ matrix by a vector: $`n^2`$ multiplications, $`L`$ times. Multiplying two $`n \times n`$ matrices in the usual way costs $`n^3`$, and there are $`L - 1`$ such products. ∎

**The weights.** If a layer computes $`z = Wh`$ and the signal arriving at $`z`$ is $`s = \partial \ell / \partial z`$, then $`\partial \ell / \partial W_{ij} = s_i h_j`$. So the gradient of $`W`$ is the outer product $`s h^\top`$, available for free during the backward pass.

![Backpropagation](figure.svg)

*The same gradient, computed in two orders. At width 1,000, one costs about a thousand times more.*

## Code

<!-- code -->
```python
import numpy as np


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
```
<!-- /code -->

## Where it breaks

The chain rule needs **differentiable** pieces. ReLU has a kink at 0, and libraries choose the slope 0 there. Then $`\mathrm{relu}(x) - \mathrm{relu}(-x)`$, which is simply $`x`$, gets slope 0 at $`x = 0`$ instead of 1. In practice inputs almost never land exactly on a kink, but the rule is a convention, not a derivative.

## Where AI uses it

- **Training every neural network.** Frameworks such as PyTorch and JAX apply this formula to any program.
- **Memory:** the backward pass needs the layers of the forward pass. This is why training takes much more memory than inference, and why gradient checkpointing exists.
- **The opposite order** is better with few inputs and many outputs. It is called forward mode.

<!-- bottom -->
---

**Check it yourself:** `python prove.py backpropagation` · [theorem.py](theorem.py)

**Next theorem:** [Convex: every local minimum is global](../../2_optimization/local_is_global/README.md)
<!-- /bottom -->
