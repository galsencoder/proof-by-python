# Least squares is a projection

<!-- top -->
[Linear algebra](../../../README.md#linear-algebra) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**The best fit is the shadow of the data on the space of possible predictions.**

## Statement

Let $`A`$ be an $`m \times n`$ matrix with linearly independent columns, and $`b \in \mathbb{R}^m`$. The function $`x \mapsto \lVert b - Ax \rVert^2`$ has exactly one minimizer:

```math
\hat{x} = (A^\top A)^{-1} A^\top b
```

It is the only vector whose residual $`b - A\hat{x}`$ is orthogonal to every column of $`A`$.

## Proof

**The formula makes sense.** If $`A^\top A x = 0`$, then $`\lVert Ax \rVert^2 = x^\top A^\top A x = 0`$, so $`Ax = 0`$ and $`x = 0`$ because the columns are independent. So $`A^\top A`$ is invertible.

**Orthogonality.** By definition of $`\hat{x}`$, we have $`A^\top (b - A\hat{x}) = A^\top b - A^\top A \hat{x} = 0`$. Conversely, this equation has only one solution.

**Pythagoras.** For any $`x`$, write $`b - Ax = (b - A\hat{x}) + A(\hat{x} - x)`$. The first part is orthogonal to the columns of $`A`$, and the second part is a combination of them. So

```math
\lVert b - Ax \rVert^2 = \lVert b - A\hat{x} \rVert^2 + \lVert A(\hat{x} - x) \rVert^2
```

The last term is positive unless $`A(\hat{x} - x) = 0`$, that is, unless $`x = \hat{x}`$. ∎

![Least squares is a projection](figure.svg)

*The residual meets the line of predictions at a right angle.*

## Code

<!-- code -->
```python
import numpy as np


def solve(A, b):
    """The normal equations. Fine for a demonstration; prefer QR or SVD in production."""
    return np.linalg.solve(A.T @ A, A.T @ b)


def check(rng):
    A, b = rng.normal(size=(50, 4)), rng.normal(size=50)
    x = solve(A, b)
    residual = b - A @ x
    assert np.abs(A.T @ residual).max() < 1e-12, "the residual is not orthogonal to the columns"
    for _ in range(1000):
        y = x + rng.normal(size=4) * 10 ** rng.uniform(-4, 1)
        distance = residual @ residual + np.sum((A @ (x - y)) ** 2)
        assert np.isclose(np.sum((b - A @ y) ** 2), distance)  # Pythagoras
    return "residual ⟂ columns, and Pythagoras holds for 1,000 rivals"


def breaks(rng):
    a = rng.normal(size=20)
    A, b = np.column_stack([a, 2 * a]), rng.normal(size=20)
    x, y = np.linalg.pinv(A) @ b, np.linalg.pinv(A) @ b + np.array([200.0, -100.0])
    assert np.isclose(np.sum((b - A @ x) ** 2), np.sum((b - A @ y) ** 2))
    return "dependent columns: weights 200 apart give the same error"
```
<!-- /code -->

## Where it breaks

With dependent columns, the best prediction $`A\hat{x}`$ is still unique, but **the weights are not**. If one column is twice another, you can move weight between them forever without changing the error. Reading such weights as "importance" makes no sense. The same trouble appears, more quietly, when two features are almost dependent.

## Where AI uses it

- **Linear regression**, and the last layer of any network trained with a squared loss.
- **Linear probes:** fitting a linear map on frozen features to see what they contain.
- **Overparameterized models** have dependent columns: many weights fit the data perfectly, and the algorithm decides which one you get.

<!-- bottom -->
---

**Used by:** [The Gauss–Markov theorem](../../4_statistics/gauss_markov/README.md)

**Check it yourself:** `python prove.py least_squares` · [theorem.py](theorem.py)

**Next theorem:** [Power iteration converges](../../1_linear_algebra/power_iteration/README.md)
<!-- /bottom -->
