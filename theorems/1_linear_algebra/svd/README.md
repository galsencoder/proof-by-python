# The singular value decomposition

<!-- top -->
[Linear algebra](../../../README.md#linear-algebra) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Every matrix, of any shape, is a rotation, a stretch, then another rotation.**

## Statement

Let $`A`$ be a real $`m \times n`$ matrix of rank $`r`$. There are orthonormal vectors $`u_1, \dots, u_r`$ in $`\mathbb{R}^m`$, orthonormal vectors $`v_1, \dots, v_r`$ in $`\mathbb{R}^n`$, and numbers $`\sigma_1 \ge \dots \ge \sigma_r > 0`$ such that

```math
A = \sum_{i=1}^{r} \sigma_i \, u_i v_i^\top
```

## Proof

The matrix $`A^\top A`$ is symmetric. By the [spectral theorem](../spectral_theorem), it has an orthonormal basis of eigenvectors $`v_1, \dots, v_n`$ with eigenvalues $`\lambda_i`$. They are not negative, since $`\lambda_i = v_i^\top A^\top A v_i = \lVert A v_i \rVert^2`$. Set $`\sigma_i = \sqrt{\lambda_i}`$, in decreasing order.

**When** $`\sigma_i > 0`$, define $`u_i = A v_i / \sigma_i`$. These vectors are orthonormal:

```math
u_i^\top u_j = \frac{v_i^\top A^\top A v_j}{\sigma_i \sigma_j} = \frac{\lambda_j \, v_i^\top v_j}{\sigma_i \sigma_j} = \begin{cases} 1 & i = j \\ 0 & i \ne j \end{cases}
```

**When** $`\sigma_i = 0`$, we have $`\lVert A v_i \rVert = 0`$, so $`A v_i = 0`$.

The $`v_i`$ form an orthonormal basis, so $`\sum_i v_i v_i^\top = I`$. Therefore

```math
A = A \sum_i v_i v_i^\top = \sum_i (A v_i) v_i^\top = \sum_{\sigma_i > 0} \sigma_i \, u_i v_i^\top
```

The number of terms is the dimension of the image of $`A`$, which is $`r`$. ∎

![The singular value decomposition](figure.svg)

*Below about 1e-8, the values computed through AᵀA are pure rounding noise.*

## Code

<!-- code -->
```python
import numpy as np


def svd_from_eigenvectors(A):
    """Exactly the construction of the proof, for a matrix of full column rank."""
    values, V = np.linalg.eigh(A.T @ A)
    values, V = values[::-1], V[:, ::-1]
    sigma = np.sqrt(np.maximum(values, 0))
    return A @ V / np.maximum(sigma, 1e-300), sigma, V


def check(rng):
    A = rng.normal(size=(8, 5))
    U, sigma, V = svd_from_eigenvectors(A)
    assert np.allclose(U.T @ U, np.eye(5)), "U is not orthonormal"
    error = np.abs(U @ np.diag(sigma) @ V.T - A).max()
    assert error < 1e-10
    return f"A = UΣVᵀ up to {error:.0e}"


def breaks(rng):
    """The theorem is exact, but squaring A destroys small singular values in floating point."""
    Q1, Q2 = (np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(2))
    A = Q1 @ np.diag([1.0, 1e-10]) @ Q2
    ours, library = svd_from_eigenvectors(A)[1][1], np.linalg.svd(A)[1][1]
    assert abs(library - 1e-10) < 1e-13
    assert abs(ours - 1e-10) > 0.5e-10
    return f"floating point: σ₂ = 1e-10 comes out as {ours:.1e}"
```
<!-- /code -->

## Where it breaks

The theorem never fails, but **the construction in the proof does, on a computer**. It uses $`A^\top A`$, which squares the singular values. In double precision, anything below about $`10^{-8} \sigma_1`$ is squared into rounding noise. Real libraries work on $`A`$ directly. A correct proof is not always a good algorithm.

## Where AI uses it

- **Compression and LoRA:** keep the largest $`\sigma_i`$ and drop the rest. See the [Eckart–Young theorem](../eckart_young).
- **Pseudo-inverse:** invert only the nonzero $`\sigma_i`$ to solve least squares, even when columns are dependent.
- **Spectral norm:** $`\sigma_1`$ is the most a layer can stretch its input.

<!-- bottom -->
---

**The proof uses:** [The spectral theorem](../../1_linear_algebra/spectral_theorem/README.md)

**Used by:** [The Eckart–Young theorem](../../1_linear_algebra/eckart_young/README.md)

**Check it yourself:** `python prove.py svd` · [theorem.py](theorem.py)

**Next theorem:** [The Eckart–Young theorem](../../1_linear_algebra/eckart_young/README.md)
<!-- /bottom -->
