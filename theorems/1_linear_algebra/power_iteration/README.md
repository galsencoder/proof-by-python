# Power iteration converges

<!-- top -->
[Linear algebra](../../../README.md#linear-algebra) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Multiply a vector by the same matrix again and again: it turns towards the top eigenvector.**

## Statement

Let $`A`$ be real symmetric with eigenvalues $`|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|`$ and orthonormal eigenvectors $`q_i`$. Start from $`x_0`$ with $`q_1^\top x_0 \ne 0`$, and let $`\theta_k`$ be the angle between $`A^k x_0`$ and the line spanned by $`q_1`$. Then

```math
\tan \theta_k \le \left| \frac{\lambda_2}{\lambda_1} \right|^k \tan \theta_0
```

## Proof

By the [spectral theorem](../spectral_theorem), write $`x_0 = \sum_i c_i q_i`$ with $`c_1 \ne 0`$. Then $`A^k x_0 = \sum_i c_i \lambda_i^k q_i`$.

The tangent of the angle to $`q_1`$ is the length of the part orthogonal to $`q_1`$, divided by the length of the part along $`q_1`$:

```math
\tan^2 \theta_k = \frac{\sum_{i \ge 2} c_i^2 \lambda_i^{2k}}{c_1^2 \lambda_1^{2k}} \le \left( \frac{\lambda_2}{\lambda_1} \right)^{2k} \frac{\sum_{i \ge 2} c_i^2}{c_1^2} = \left( \frac{\lambda_2}{\lambda_1} \right)^{2k} \tan^2 \theta_0
```

Take square roots. ∎

![Power iteration converges](figure.svg)

*The gap between the two largest eigenvalues sets the speed. A ratio close to 1 is slow.*

## Code

<!-- code -->
```python
import numpy as np


def tangent(x, q):
    """Tangent of the angle between x and the unit vector q."""
    along = q @ x
    return np.linalg.norm(x - along * q) / abs(along)


def check(rng):
    Q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    values = np.array([3.0, -2.4, 2.0, 1.0, -0.5, 0.1])
    A, x = Q @ np.diag(values) @ Q.T, rng.normal(size=6)
    start = tangent(x, Q[:, 0])
    for k in range(1, 61):
        x = A @ x
        x /= np.linalg.norm(x)
        assert tangent(x, Q[:, 0]) <= (2.4 / 3) ** k * start + 1e-12
    return f"angle after 60 steps: {tangent(x, Q[:, 0]):.0e}, below the bound at every step"


def breaks(rng):
    A, x = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([1.0, 0.0])  # eigenvalues 1 and -1
    for _ in range(1000):
        x = A @ x
    assert np.array_equal(x, [1, 0]) and np.array_equal(A @ x, [0, 1])
    return "eigenvalues 1 and −1: the vector flips forever"
```
<!-- /code -->

## Where it breaks

If $`|\lambda_1| = |\lambda_2|`$, there may be no limit. With eigenvalues $`1`$ and $`-1`$, the vector swaps between two directions forever. The start matters too: if $`q_1^\top x_0 = 0`$ exactly, the top direction never appears in exact arithmetic. Rounding errors often bring it back, by luck.

## Where AI uses it

- **PageRank** uses the same idea on a matrix that is not symmetric. There, the proof needs the Perron–Frobenius theorem.
- **Spectral normalization** runs one step per update on $`W^\top W`$ to estimate the largest singular value of a layer.
- **Sharpness:** the top Hessian eigenvalue of a network is found this way, with Hessian-vector products and no full matrix.

<!-- bottom -->
---

**The proof uses:** [The spectral theorem](../../1_linear_algebra/spectral_theorem/README.md)

**Check it yourself:** `python prove.py power_iteration` · [theorem.py](theorem.py)

**Next theorem:** [Backpropagation](../../2_optimization/backpropagation/README.md)
<!-- /bottom -->
