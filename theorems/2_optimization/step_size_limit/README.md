# The step size limit, 2 / λmax

<!-- top -->
[Calculus and optimization](../../../README.md#calculus-and-optimization) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**There is a sharp line between a learning rate that works and one that explodes.**

## Statement

Let $`f(x) = \frac{1}{2} x^\top A x`$ with $`A`$ symmetric and positive definite, with eigenvalues $`0 < \lambda_1 \le \dots \le \lambda_n`$. Gradient descent with constant step $`\eta`$ converges to the minimum from every starting point if and only if

```math
0 < \eta < \frac{2}{\lambda_n}
```

## Proof

The gradient is $`Ax`$, so $`x_{k+1} = (I - \eta A) x_k`$. By the [spectral theorem](../../1_linear_algebra/spectral_theorem), take coordinates along the eigenvectors of $`A`$. Each coordinate evolves alone:

```math
x_k^{(i)} = (1 - \eta \lambda_i)^k \, x_0^{(i)}
```

This goes to 0 for every starting value if and only if $`|1 - \eta \lambda_i| < 1`$, that is, $`0 < \eta \lambda_i < 2`$. All coordinates must satisfy this condition, and the largest eigenvalue is the strictest: $`0 < \eta < 2 / \lambda_n`$. ∎

**The best step.** The slowest coordinate shrinks by $`\max_i |1 - \eta \lambda_i|`$ at each step. This is smallest when both ends are equal, $`1 - \eta \lambda_1 = \eta \lambda_n - 1`$. Then $`\eta = 2 / (\lambda_1 + \lambda_n)`$, and with $`\kappa = \lambda_n / \lambda_1`$ the factor is $`(\kappa - 1) / (\kappa + 1)`$.

![The step size limit, 2 / λmax](figure.svg)

*Three step sizes that differ by a few percent: convergence, stagnation, explosion.*

## Code

<!-- code -->
```python
import numpy as np


def run(A, x, step, steps=3000):
    for _ in range(steps):
        x = x - step * A @ x
        if np.linalg.norm(x) > 1e12:
            break
    return np.linalg.norm(x)


def check(rng):
    for _ in range(20):
        B = rng.normal(size=(8, 5))
        A, x = B.T @ B, rng.normal(size=5)
        limit = 2 / np.linalg.eigvalsh(A)[-1]
        assert run(A, x, 0.98 * limit) < 1e-6
        assert run(A, x, 1.02 * limit) > 1e6
    return "20 problems: 2% below the limit converges, 2% above explodes"


def breaks(rng):
    """f(x) = log cosh x has curvature 1 at its minimum, so the 'limit' is 2. Take 2.5."""
    x, path = 0.1, []
    for _ in range(1000):
        x = x - 2.5 * np.tanh(x)
        path.append(x)
    assert 0.5 < min(np.abs(path[-100:])) and max(np.abs(path)) < 3
    return f"not quadratic: step 2.5 > 2 never explodes, it bounces at ±{abs(x):.2f}"
```
<!-- /code -->

## Where it breaks

The curvature of a quadratic is the same everywhere. On other functions it changes, and crossing the limit does not always mean explosion. With $`f(x) = \log \cosh x`$ and a step of 2.5, above the limit of 2 at the minimum, the iterates settle into a bounded back-and-forth. Networks trained with full-batch gradient descent are often seen near this limit, a regime called the **edge of stability**.

## Where AI uses it

- **Loss spikes** with a high learning rate often mean that the top curvature crossed $`2/\eta`$.
- **Learning rate warmup** gives the network time to leave regions of high curvature.
- **Preconditioning**, which Adam approximates, tries to bring all curvatures closer together, so that $`\kappa`$ is small.

<!-- bottom -->
---

**The proof uses:** [The spectral theorem](../../1_linear_algebra/spectral_theorem/README.md)

**Check it yourself:** `python prove.py step_size_limit` · [theorem.py](theorem.py)

**Next theorem:** [The central limit theorem](../../3_probability/central_limit/README.md)
<!-- /bottom -->
