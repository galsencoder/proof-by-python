# The James–Stein paradox

<!-- top -->
[Statistics](../../../README.md#statistics) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**To estimate the price of rice, the height of a tower and the speed of a car, it pays to mix the three.**

## Statement

Let $`X \sim \mathcal{N}(\theta, I_d)`$ with $`d \ge 3`$ and $`\theta`$ unknown. Define

```math
\delta(X) = \left( 1 - \frac{d - 2}{\lVert X \rVert^2} \right) X
```

Then, for **every** $`\theta \in \mathbb{R}^d`$,

```math
\mathbb{E} \lVert \delta(X) - \theta \rVert^2 < \mathbb{E} \lVert X - \theta \rVert^2 = d
```

## Proof

**Stein's lemma.** If $`X_i \sim \mathcal{N}(\theta_i, 1)`$ and $`h`$ is regular enough, integration by parts against the Gaussian density gives

```math
\mathbb{E}[(X_i - \theta_i) h(X)] = \mathbb{E}[\partial_i h(X)]
```

**Expand the error.** Let $`c = d - 2`$. Then

```math
\mathbb{E} \lVert \delta(X) - \theta \rVert^2 = d - 2c \; \mathbb{E}\left[ \sum_i (X_i - \theta_i) \frac{X_i}{\lVert X \rVert^2} \right] + c^2 \; \mathbb{E}\left[ \frac{1}{\lVert X \rVert^2} \right]
```

**Use the lemma** with $`h(X) = X_i / \lVert X \rVert^2`$:

```math
\sum_i \partial_i \left( \frac{X_i}{\lVert X \rVert^2} \right) = \sum_i \left( \frac{1}{\lVert X \rVert^2} - \frac{2 X_i^2}{\lVert X \rVert^4} \right) = \frac{d - 2}{\lVert X \rVert^2}
```

**Put together**, with $`c = d - 2`$:

```math
\mathbb{E} \lVert \delta(X) - \theta \rVert^2 = d - (d - 2)^2 \; \mathbb{E}\left[ \frac{1}{\lVert X \rVert^2} \right] < d
```

For $`d \ge 3`$ the last expectation is finite and positive, and the singularity at 0 is mild enough for the lemma to apply. ∎

![The James–Stein paradox](figure.svg)

*James–Stein stays below the dashed line for every true value. With more means, the gain is larger.*

## Code

<!-- code -->
```python
import numpy as np


def james_stein(x):
    d = x.shape[-1]
    return (1 - (d - 2) / np.sum(x**2, axis=-1, keepdims=True)) * x


def risks(theta, rng, repeats=200000):
    """Mean squared errors, per coordinate: the obvious estimator, then James–Stein."""
    x = theta + rng.normal(size=(repeats, len(theta)))
    return np.mean((x - theta) ** 2, axis=0), np.mean((james_stein(x) - theta) ** 2, axis=0)


def check(rng):
    results = []
    for size in (0.0, 1.0, 3.0, 10.0):
        obvious, stein = risks(np.full(10, size) / np.sqrt(10), rng)
        assert stein.sum() < obvious.sum()
        results.append(stein.sum())
    return "total error in dimension 10, obvious = 10, James–Stein = " + ", ".join(f"{r:.1f}" for r in results)


def breaks(rng):
    """The total improves, but one particular coordinate can get worse."""
    obvious, stein = risks(np.array([4.0] + [0.0] * 9), rng)
    assert stein.sum() < obvious.sum() and stein[0] > 1.5 * obvious[0]
    return f"a single coordinate can lose: its error goes from {obvious[0]:.1f} to {stein[0]:.1f}"
```
<!-- /code -->

## Where it breaks

- **In dimension 1 or 2** the gain disappears: the obvious estimator cannot be beaten everywhere.
- **Only the total error improves.** One coordinate, taken alone, can get much worse. In the check, a large value surrounded by zeros is pulled the wrong way.

So the paradox is less strange than it looks. Nobody learns anything about rice from towers. The gain comes from the sum of the errors.

## Where AI uses it

- **Weight decay and ridge regression** follow the same idea: shrink towards zero, accept some bias, and lower the total error.
- **Empirical Bayes** and hierarchical models shrink many noisy estimates towards a common value.
- **Many small groups:** rankings of schools, hospitals or players are more reliable after shrinkage.

<!-- bottom -->
---

**Check it yourself:** `python prove.py james_stein` · [theorem.py](theorem.py)

**Next theorem:** [Gibbs' inequality: KL ≥ 0](../../5_information/gibbs_inequality/README.md)
<!-- /bottom -->
