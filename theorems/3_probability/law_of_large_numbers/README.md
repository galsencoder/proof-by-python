# The law of large numbers

<!-- top -->
[Probability](../../../README.md#probability) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Take enough samples and the average finds the truth. Unless the tails are too heavy.**

## Statement

Let $`X_1, X_2, \dots`$ be independent, with the same mean $`\mu`$ and the same finite variance $`\sigma^2`$, and let $`\bar{X}_n`$ be the average of the first $`n`$. For every $`\varepsilon > 0`$,

```math
\mathbb{P}\big( |\bar{X}_n - \mu| \ge \varepsilon \big) \le \frac{\sigma^2}{n \varepsilon^2} \longrightarrow 0
```

## Proof

**Markov.** If $`Y \ge 0`$ and $`c > 0`$, then $`Y \ge c \, \mathbf{1}_{Y \ge c}`$. Taking expectations, $`\mathbb{P}(Y \ge c) \le \mathbb{E}[Y] / c`$.

**Variance of the average.** The variables are independent, so variances add up:

```math
\mathbb{E}\big[ (\bar{X}_n - \mu)^2 \big] = \frac{1}{n^2} \sum_{i=1}^n \sigma^2 = \frac{\sigma^2}{n}
```

**Chebyshev.** Apply Markov to $`Y = (\bar{X}_n - \mu)^2`$ with $`c = \varepsilon^2`$. ∎

This is the weak law, with a simple rate. With a finite mean only, the average still converges, but the proof is longer.

![The law of large numbers](figure.svg)

*The black averages settle. The orange ones, from a Cauchy distribution, keep jumping.*

## Code

<!-- code -->
```python
import numpy as np


def miss_rate(draw, mean, n, eps, repeats=4000):
    """How often the average of n draws is at least eps away from the mean."""
    return np.mean(np.abs(draw(size=(repeats, n)).mean(axis=1) - mean) >= eps)


def check(rng):
    eps, rates = 0.2, []
    for n in (25, 100, 400, 1600):
        rate = miss_rate(rng.exponential, 1.0, n, eps)  # mean 1, variance 1
        assert rate <= 1 / (n * eps**2)
        rates.append(rate)
    assert rates[-1] == 0
    return "chance to miss by 0.2: " + " → ".join(f"{r:.1%}" for r in rates)


def breaks(rng):
    few = miss_rate(rng.standard_cauchy, 0.0, 10, 1.0)
    many = miss_rate(rng.standard_cauchy, 0.0, 2000, 1.0)
    assert abs(few - 0.5) < 0.05 and abs(many - 0.5) < 0.05
    return f"Cauchy: misses {few:.0%} of the time with 10 draws, {many:.0%} with 2,000"
```
<!-- /code -->

## Where it breaks

The Cauchy distribution looks like a bell but has **no mean**. The average of $`n`$ Cauchy draws has exactly the same distribution as a single draw: collecting more data brings nothing. Independence matters too. A million copies of the same measurement are still one measurement.

## Where AI uses it

- **Mini-batch gradients** estimate the gradient over the whole dataset.
- **Test accuracy** is an average, and gets more reliable as the test set grows.
- **Monte Carlo** methods replace an integral by an average, with an error that shrinks like $`1/\sqrt{n}`$ whatever the dimension, for a fixed variance.

<!-- bottom -->
---

**Check it yourself:** `python prove.py law_of_large_numbers` · [theorem.py](theorem.py)

**Next theorem:** [The bias–variance decomposition](../../4_statistics/bias_variance/README.md)
<!-- /bottom -->
