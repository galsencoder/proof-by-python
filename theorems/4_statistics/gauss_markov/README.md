# The Gauss–Markov theorem

<!-- top -->
[Statistics](../../../README.md#statistics) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**If you want a linear estimator that is right on average, least squares cannot be beaten.**

## Statement

Let $`y = X \beta + e`$, where $`X`$ is a fixed $`n \times p`$ matrix of rank $`p`$, $`\mathbb{E}[e] = 0`$ and $`\mathrm{Cov}(e) = \sigma^2 I`$. Let $`\hat{\beta} = (X^\top X)^{-1} X^\top y`$. For every linear estimator $`\tilde{\beta} = Cy`$ that is unbiased for all $`\beta`$, the matrix

```math
\mathrm{Cov}(\tilde{\beta}) - \mathrm{Cov}(\hat{\beta})
```

is positive semidefinite. So for every fixed vector $`a`$, the variance of $`a^\top \tilde{\beta}`$ is at least that of $`a^\top \hat{\beta}`$.

## Proof

**Unbiased means** $`CX = I`$. Indeed $`\mathbb{E}[Cy] = CX\beta`$ must equal $`\beta`$ for every $`\beta`$.

**Compare with least squares.** Let $`C_0 = (X^\top X)^{-1} X^\top`$ and $`D = C - C_0`$. Since $`C_0 X = I`$ as well, $`DX = 0`$. Therefore $`D C_0^\top = D X (X^\top X)^{-1} = 0`$, and

```math
\mathrm{Cov}(\tilde{\beta}) = \sigma^2 C C^\top = \sigma^2 (C_0 + D)(C_0 + D)^\top = \sigma^2 C_0 C_0^\top + \sigma^2 D D^\top = \mathrm{Cov}(\hat{\beta}) + \sigma^2 D D^\top
```

The matrix $`D D^\top`$ is positive semidefinite, since $`a^\top D D^\top a = \lVert D^\top a \rVert^2`$. ∎

![The Gauss–Markov theorem](figure.svg)

*Both estimators are right on average. Least squares is much less spread out.*

## Code

<!-- code -->
```python
import numpy as np


def ols(X):
    """The matrix C such that the estimate is C @ y."""
    return np.linalg.pinv(X)


def check(rng):
    X, smallest = rng.normal(size=(30, 4)), np.inf
    residual_maker = np.eye(30) - X @ ols(X)
    for _ in range(500):  # every linear unbiased rival is OLS + D with DX = 0
        C = ols(X) + rng.normal(size=(4, 30)) @ residual_maker
        assert np.allclose(C @ X, np.eye(4))
        extra = C @ C.T - ols(X) @ ols(X).T
        smallest = min(smallest, np.linalg.eigvalsh(extra)[0])
    assert smallest > 0
    return "500 unbiased rivals: more variance in every direction"


def breaks(rng):
    """Noise with unequal variances: weighting the data beats ordinary least squares."""
    X, variances = rng.normal(size=(100, 2)), np.logspace(-2, 2, 100)
    W = X.T / variances
    weighted = np.linalg.solve(W @ X, W)
    risk = [np.trace(C * variances @ C.T) for C in (ols(X), weighted)]
    assert np.allclose(weighted @ X, np.eye(2)) and risk[0] > 10 * risk[1]
    return f"unequal noise: weighted least squares has {risk[0] / risk[1]:.0f} times less variance"
```
<!-- /code -->

## Where it breaks

Each assumption is needed.

- **Equal, uncorrelated noise.** If some measurements are much noisier, weighting them less is still unbiased and much better.
- **Unbiased.** Accept a little bias and you can do better: see the [James–Stein estimator](../james_stein) and ridge regression.
- **Linear.** With heavy-tailed noise, nonlinear estimators such as least absolute deviations can win.

No Gaussian assumption is needed, contrary to a common belief.

## Where AI uses it

- **Linear regression** as a baseline: before a complex model, check that it beats this.
- **A/B tests** adjusted with covariates are linear regressions.
- **The reason for regularization:** the theorem only protects least squares against unbiased rivals. Machine learning often looks elsewhere.

<!-- bottom -->
---

**The proof uses:** [Least squares is a projection](../../1_linear_algebra/least_squares/README.md)

**Check it yourself:** `python prove.py gauss_markov` · [theorem.py](theorem.py)

**Next theorem:** [The James–Stein paradox](../../4_statistics/james_stein/README.md)
<!-- /bottom -->
