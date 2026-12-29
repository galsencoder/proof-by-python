# The Eckart–Young theorem

<!-- top -->
[Linear algebra](../../../README.md#linear-algebra) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**To compress a matrix, keep its largest singular values. Nothing of the same rank does better.**

## Statement

Let $`A = \sum_i \sigma_i u_i v_i^\top`$ be a [singular value decomposition](../svd), and let $`A_k`$ be the sum of its first $`k`$ terms, with $`k`$ smaller than the rank of $`A`$. For every matrix $`B`$ of rank at most $`k`$,

```math
\lVert A - B \rVert_2 \;\ge\; \lVert A - A_k \rVert_2 = \sigma_{k+1}
```

where $`\lVert \cdot \rVert_2`$ is the spectral norm, the largest stretch of a unit vector. The truncation $`A_k`$ is also the best choice for the Frobenius norm.

## Proof

**The error of** $`A_k`$. The matrix $`A - A_k = \sum_{i > k} \sigma_i u_i v_i^\top`$ is itself written as an SVD. Its largest singular value is $`\sigma_{k+1}`$.

**No one does better.** Let $`B`$ have rank at most $`k`$, with $`n`$ columns. Its kernel has dimension at least $`n - k`$. The span of $`v_1, \dots, v_{k+1}`$ has dimension $`k + 1`$. Since $`(n - k) + (k + 1) > n`$, these two subspaces share a unit vector $`x`$. For this vector, $`Bx = 0`$, so

```math
\lVert A - B \rVert_2^2 \ge \lVert (A - B) x \rVert^2 = \lVert A x \rVert^2 = \sum_{i=1}^{k+1} \sigma_i^2 (v_i^\top x)^2 \ge \sigma_{k+1}^2 \sum_{i=1}^{k+1} (v_i^\top x)^2 = \sigma_{k+1}^2
```

The last step uses that $`x`$ is a unit vector in the span of $`v_1, \dots, v_{k+1}`$. This proves the spectral case. The Frobenius case needs a different argument, not given here. ∎

![The Eckart–Young theorem](figure.svg)

*Orange: the truncated SVD. Grey: other approximations of the same rank. None goes below.*

## Code

<!-- code -->
```python
import numpy as np


def truncate(A, k):
    U, sigma, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] * sigma[:k] @ Vt[:k]


def spectral_norm(A):
    return np.linalg.svd(A, compute_uv=False)[0]


def check(rng):
    A = rng.normal(size=(12, 9))
    sigma, k = np.linalg.svd(A, compute_uv=False), 3
    best = spectral_norm(A - truncate(A, k))
    assert np.isclose(best, sigma[k])
    for _ in range(500):  # rivals: random rank-3 matrices, and small nudges of the winner
        far = rng.normal(size=(12, k)) @ rng.normal(size=(k, 9))
        near = truncate(truncate(A, k) + 0.05 * rng.normal(size=A.shape), k)
        assert min(spectral_norm(A - far), spectral_norm(A - near)) >= sigma[k] - 1e-12
    return f"error = σ₄ = {best:.3f}, and 1,000 rivals do no better"


def breaks(rng):
    """With missing entries filled by zeros, the truncated SVD is no longer the best fit."""
    seen = rng.random((30, 30)) < 0.5
    truth = np.ones((30, 30))  # rank 1, and it fits every seen entry exactly
    guess = truncate(truth * seen, 1)
    error = np.sqrt(np.mean((guess - truth)[seen] ** 2))
    assert error > 0.3
    return f"missing data: a perfect rank-1 fit exists, the SVD misses by {error:.2f}"
```
<!-- /code -->

## Where it breaks

The theorem measures the error on **all** entries, with equal weights. If some entries are missing, filling them with zeros and truncating is not optimal. In the check, a perfect rank-1 answer exists and the truncated SVD misses it. This is why recommender systems use other algorithms for incomplete tables.

## Where AI uses it

- **Principal component analysis:** projecting centered data on its first $`k`$ components is exactly this truncation.
- **Compressing layers:** replace a weight matrix by two thin ones. The next singular value tells you the price.
- **LoRA:** fine-tuning with a low-rank update works well when the ideal change has quickly decreasing singular values.

<!-- bottom -->
---

**The proof uses:** [The singular value decomposition](../../1_linear_algebra/svd/README.md)

**Check it yourself:** `python prove.py eckart_young` · [theorem.py](theorem.py)

**Next theorem:** [Least squares is a projection](../../1_linear_algebra/least_squares/README.md)
<!-- /bottom -->
