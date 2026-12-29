# The Cramér–Rao bound

<!-- top -->
[Statistics](../../../README.md#statistics) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Data carries a limited amount of information, and no clever unbiased formula can extract more.**

## Statement

Let $`X_1, \dots, X_n`$ be independent with density $`p_\theta`$, where $`\theta`$ is a real parameter. The **Fisher information** is

```math
I(\theta) = \mathbb{E}_\theta\left[ \left( \frac{\partial}{\partial \theta} \log p_\theta(X) \right)^2 \right]
```

Assume $`0 < I(\theta) < \infty`$, and that derivatives in $`\theta`$ can be exchanged with the integrals below. Then every unbiased estimator $`T(X_1, \dots, X_n)`$ of $`\theta`$ satisfies

```math
\mathrm{Var}_\theta(T) \ge \frac{1}{n \, I(\theta)}
```

## Proof

Let $`x = (x_1, \dots, x_n)`$ have joint density $`p_\theta(x) = \prod_i p_\theta(x_i)`$, and let $`S = \partial_\theta \log p_\theta(x)`$ be the **score**. Note that $`\partial_\theta p_\theta = S \, p_\theta`$.

**The score has mean zero.** Differentiate $`\int p_\theta(x) \, dx = 1`$ to get $`\mathbb{E}[S] = \int S p_\theta \, dx = 0`$. The score is a sum of $`n`$ independent terms with mean zero, so $`\mathrm{Var}(S) = n I(\theta)`$.

**Its covariance with** $`T`$ **is 1.** Differentiate $`\int T(x) p_\theta(x) \, dx = \theta`$ to get $`\mathbb{E}[T S] = 1`$. Since $`\mathbb{E}[S] = 0`$, this is $`\mathrm{Cov}(T, S)`$.

**Cauchy–Schwarz.**

```math
1 = \mathrm{Cov}(T, S)^2 \le \mathrm{Var}(T) \, \mathrm{Var}(S) = \mathrm{Var}(T) \, n I(\theta)
```

Divide by $`n I(\theta)`$. ∎

![The Cramér–Rao bound](figure.svg)

*For Gaussian data the mean sits exactly on the bound. The median wastes about a third of the data.*

## Code

<!-- code -->
```python
import numpy as np


def check(rng):
    """Mean of a Gaussian with variance 1: the Fisher information is 1, so the bound is 1/n."""
    n, x = 101, rng.normal(size=(40000, 101))
    mean, median, trimmed = (n * v.var() for v in (x.mean(1), np.median(x, 1), np.sort(x, 1)[:, 10:-10].mean(1)))
    assert abs(mean - 1) < 0.03 and median > 1.4 and trimmed > 1.02
    return f"variance ÷ bound: mean {mean:.2f}, trimmed mean {trimmed:.2f}, median {median:.2f}"


def breaks(rng):
    """Uniform on [0, θ]: the support moves with θ, and the proof falls apart."""
    n, theta = 100, 1.0
    estimate = (n + 1) / n * rng.uniform(0, theta, size=(40000, n)).max(axis=1)
    false_bound = theta**2 / n
    assert abs(estimate.mean() - theta) < 1e-3 and estimate.var() < false_bound / 50
    return f"uniform on [0, θ]: unbiased, and {false_bound / estimate.var():.0f} times below the 'bound'"
```
<!-- /code -->

## Where it breaks

The exchange of derivative and integral is not a detail. For the uniform distribution on $`[0, \theta]`$, the interval itself depends on $`\theta`$, and the proof fails. The rescaled maximum is unbiased with variance $`\theta^2 / (n(n+2))`$, far below what the formula would allow. The bound also says nothing about **biased** estimators, which can be more accurate.

## Where AI uses it

- **Maximum likelihood** reaches this bound when $`n`$ is large, under regularity conditions.
- **Natural gradient:** the Fisher information measures how much a small change of weights changes the model's predictions, and is used to rescale the updates.
- **Experiment design:** choose the measurements that carry the most information.

<!-- bottom -->
---

**Check it yourself:** `python prove.py cramer_rao` · [theorem.py](theorem.py)

**Next theorem:** [The Gauss–Markov theorem](../../4_statistics/gauss_markov/README.md)
<!-- /bottom -->
