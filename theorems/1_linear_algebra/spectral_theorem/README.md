# The spectral theorem

<!-- top -->
[Linear algebra](../../../README.md#linear-algebra) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Every symmetric matrix is just a stretch along perpendicular axes.**

## Statement

Let $`A`$ be a real symmetric $`n \times n`$ matrix. There is an orthogonal matrix $`Q`$ and a real diagonal matrix $`\Lambda`$ such that

```math
A = Q \Lambda Q^\top
```

The columns of $`Q`$ are eigenvectors of $`A`$ and the entries of $`\Lambda`$ are the eigenvalues.

## Proof

**Find one eigenvector.** The function $`x \mapsto x^\top A x`$ is continuous and the unit sphere is compact, so it has a maximizer $`q`$. Take any unit vector $`v \perp q`$ and walk along the sphere from $`q`$ towards $`v`$:

```math
g(t) = (\cos t \, q + \sin t \, v)^\top A \, (\cos t \, q + \sin t \, v)
```

Since $`q`$ is a maximizer, $`g'(0) = 2 v^\top A q = 0`$. This holds for every $`v \perp q`$, so $`Aq`$ has no component orthogonal to $`q`$. Hence $`Aq = \lambda q`$ for some real $`\lambda`$.

**Repeat in one dimension less.** If $`v \perp q`$, then $`q^\top A v = (Aq)^\top v = \lambda q^\top v = 0`$. So $`A`$ sends the subspace $`q^\perp`$ into itself, where it is still symmetric. By induction on $`n`$, we get $`n`$ orthonormal eigenvectors. Put them in the columns of $`Q`$: then $`AQ = Q\Lambda`$, and $`A = Q\Lambda Q^\top`$. ∎

![The spectral theorem](figure.svg)

*A symmetric matrix turns the circle into an ellipse. The eigenvectors are the axes of that ellipse.*

## Code

<!-- code -->
```python
import numpy as np


def diagonalize(A, sweeps=12):
    """Jacobi's method: rotate two axes at a time until nothing is left off the diagonal."""
    D, Q = A.copy(), np.eye(len(A))
    for _ in range(sweeps):
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                angle = 0.5 * np.arctan2(2 * D[i, j], D[j, j] - D[i, i])
                R = np.eye(len(A))
                R[[i, j], [i, j]] = np.cos(angle)
                R[i, j], R[j, i] = np.sin(angle), -np.sin(angle)
                D, Q = R.T @ D @ R, Q @ R
    return np.diag(D), Q


def check(rng):
    A = rng.normal(size=(6, 6))
    A = A + A.T
    values, Q = diagonalize(A)
    assert np.allclose(Q.T @ Q, np.eye(6)), "Q is not orthogonal"
    error = np.abs(Q @ np.diag(values) @ Q.T - A).max()
    assert error < 1e-10
    return f"A = QΛQᵀ up to {error:.0e}"


def breaks(rng):
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    v = rng.normal(size=(2, 1000))
    cosine = (v * (turn @ v)).sum(0) / (v**2).sum(0)
    assert np.abs(cosine).max() < 1e-12
    return "not symmetric: a quarter turn moves every direction"
```
<!-- /code -->

## Where it breaks

Remove the symmetry and everything can go. A quarter turn moves every direction of the plane, so it has no real eigenvector at all. The shear with rows $`(1, 1)`$ and $`(0, 1)`$ has only one eigenvector direction: it cannot be diagonalized, even with complex numbers.

## Where AI uses it

- **Principal component analysis:** a covariance matrix is symmetric, so the data always has perpendicular principal axes.
- **Loss landscapes:** the Hessian of a twice continuously differentiable loss is symmetric. Its eigenvalues are the curvatures.

<!-- bottom -->
---

**Used by:** [The singular value decomposition](../../1_linear_algebra/svd/README.md), [Power iteration converges](../../1_linear_algebra/power_iteration/README.md), [The step size limit, 2 / λmax](../../2_optimization/step_size_limit/README.md)

**Check it yourself:** `python prove.py spectral_theorem` · [theorem.py](theorem.py)

**Next theorem:** [The singular value decomposition](../../1_linear_algebra/svd/README.md)
<!-- /bottom -->
