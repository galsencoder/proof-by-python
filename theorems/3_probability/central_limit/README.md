# The central limit theorem

<!-- top -->
[Probability](../../../README.md#probability) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Add up many small independent effects, and the bell curve appears, whatever you started from.**

## Statement

Let $`X_1, X_2, \dots`$ be independent and identically distributed, with mean $`\mu`$ and finite variance $`\sigma^2 > 0`$. Then, in distribution,

```math
\sqrt{n} \; \frac{\bar{X}_n - \mu}{\sigma} \longrightarrow \mathcal{N}(0, 1)
```

## Proof

Let $`Y_i = (X_i - \mu) / \sigma`$, with mean 0 and variance 1, and let $`\phi(t) = \mathbb{E}[e^{itY_1}]`$ be its characteristic function.

**Near zero.** Since $`Y_1`$ has a finite second moment, $`\phi`$ has a second-order Taylor expansion:

```math
\phi(t) = 1 + i t \, \mathbb{E}[Y_1] - \frac{t^2}{2} \mathbb{E}[Y_1^2] + o(t^2) = 1 - \frac{t^2}{2} + o(t^2)
```

**The sum.** The normalized average is $`Z_n = \frac{1}{\sqrt{n}} \sum_{i=1}^n Y_i`$. By independence, its characteristic function is a product. For each fixed $`t`$,

```math
\mathbb{E}[e^{itZ_n}] = \phi\left( \frac{t}{\sqrt{n}} \right)^n = \left( 1 - \frac{t^2}{2n} + o\left( \frac{1}{n} \right) \right)^n \longrightarrow e^{-t^2/2}
```

This limit is the characteristic function of $`\mathcal{N}(0, 1)`$. By Lévy's continuity theorem, which we admit here, convergence of characteristic functions gives convergence in distribution. ∎

![The central limit theorem](figure.svg)

*One exponential draw is very asymmetric. The average of ten is already close to the bell.*

## Code

<!-- code -->
```python
import math

import numpy as np


def bell(x):
    """Cumulative distribution of the standard Gaussian."""
    return np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x])


def distance_to_bell(n, rng, repeats=20000):
    """Largest gap between the law of the normalized average and the Gaussian."""
    z = np.sort((rng.gamma(n, size=repeats) - n) / math.sqrt(n))  # a sum of n exponentials is a gamma
    return np.abs(np.arange(1, repeats + 1) / repeats - bell(z)).max()


def check(rng):
    gaps = [distance_to_bell(n, rng) for n in (1, 10, 100, 1000)]
    assert gaps[0] > 0.1 and gaps[-1] < 0.015
    return "distance to the bell: " + " → ".join(f"{g:.3f}" for g in gaps)


def breaks(rng):
    """Pareto with exponent 1.5: finite mean (3), infinite variance."""
    def spread(n):
        z = math.sqrt(n) * ((1 + rng.pareto(1.5, size=(1000, n))).mean(axis=1) - 3)
        return np.subtract(*np.percentile(z, [75, 25]))

    small, large = spread(100), spread(10000)
    assert large > 1.6 * small
    return f"infinite variance: the spread should settle, it grows from {small:.1f} to {large:.1f}"
```
<!-- /code -->

## Where it breaks

The variance must be **finite**. For a Pareto distribution with exponent 1.5, the normalized average never settles: its spread keeps growing with $`n`$. Also, the theorem describes the center of the distribution. It says little about very rare events at a fixed $`n`$.

## Where AI uses it

- **Error bars:** the usual "± 1.96 standard errors" on a benchmark comes from here. Report it.
- **Wide layers:** a neuron that adds many independent inputs is almost Gaussian at initialization.
- **Gradient noise** is often modeled as Gaussian for this reason. Several studies observe heavier tails, and then this model fails.

<!-- bottom -->
---

**Check it yourself:** `python prove.py central_limit` · [theorem.py](theorem.py)

**Next theorem:** [Hoeffding's inequality](../../3_probability/hoeffding/README.md)
<!-- /bottom -->
