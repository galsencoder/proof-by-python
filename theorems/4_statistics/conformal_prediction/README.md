# Conformal prediction

<!-- top -->
[Statistics](../../../README.md#statistics) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Put a guaranteed interval around any black box, with one sort and one count.**

## Statement

Let $`S_1, \dots, S_n`$ be the scores of $`n`$ calibration examples (for instance $`|y - \text{prediction}|`$) and $`S_{n+1}`$ the score of a new example. Assume the $`n + 1`$ scores are **exchangeable**: shuffling them does not change their joint distribution. For $`0 < \alpha < 1`$, let $`k = \lceil (n + 1)(1 - \alpha) \rceil`$ and let $`\hat{q}`$ be the $`k`$-th smallest calibration score, or $`+\infty`$ if $`k > n`$. Then

```math
\mathbb{P}(S_{n+1} \le \hat{q}) \ge 1 - \alpha
```

If the scores are almost surely distinct, this probability is also at most $`1 - \alpha + \frac{1}{n + 1}`$.

## Proof

If $`k > n`$, the threshold is infinite and the first claim is clear. Suppose $`k \le n`$.

**No ties.** The new score satisfies $`S_{n+1} \le \hat{q}`$ exactly when it is among the $`k`$ smallest of all $`n + 1`$ scores. By exchangeability, its rank is equally likely to be $`1, 2, \dots, n + 1`$. So

```math
\mathbb{P}(S_{n+1} \le \hat{q}) = \frac{k}{n + 1}
```

By definition of $`k`$, we have $`(n + 1)(1 - \alpha) \le k < (n + 1)(1 - \alpha) + 1`$. Dividing by $`n + 1`$ gives both bounds. If $`k > n`$, the probability is $`1`$, and then $`1 - \alpha > n / (n+1)`$, so the upper bound holds too.

**With ties,** break them at random: this keeps exchangeability. If the rank is at most $`k`$ after breaking ties, then $`S_{n+1} \le \hat{q}`$ still holds, so the probability is at least $`k / (n + 1)`$. ∎

Nothing was assumed about the model or the distribution of the data.

![Conformal prediction](figure.svg)

*The guarantee is exact as long as nothing changes. Under a shift, coverage falls silently.*

## Code

<!-- code -->
```python
import math

import numpy as np


def threshold(scores, alpha):
    """The k-th smallest calibration score, with k = ⌈(n + 1)(1 − α)⌉."""
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def coverage(rng, shift=0.0, n=99, alpha=0.1, repeats=20000):
    """A terrible model: it always answers 0, while y depends on x. Score = |y − prediction|."""
    draw = lambda size, s: np.exp(rng.normal(s, 1, size=size)) + rng.normal(size=size)
    calibration, test = np.abs(draw((repeats, n), 0.0)), np.abs(draw(repeats, shift))
    return np.mean([t <= threshold(c, alpha) for c, t in zip(calibration, test)])


def check(rng):
    covered = coverage(rng)
    assert 0.89 < covered < 0.91  # between 1 − α and 1 − α + 1/(n + 1), up to simulation noise
    return f"asked 90%, got {covered:.1%}, with a model that always answers 0"


def breaks(rng):
    covered = coverage(rng, shift=1.0)
    assert covered < 0.75
    return f"the world changes after calibration: coverage falls to {covered:.0%}"
```
<!-- /code -->

## Where it breaks

**Exchangeability is the whole contract.** If the world changes after calibration, or if the data is a time series, the guarantee is lost. It is also an average: 90% overall can hide 99% for one group of users and 60% for another. And a bad model still gets valid intervals, but they are uselessly wide.

## Where AI uses it

- **Medicine, credit, forecasting:** give an interval with a guarantee instead of a single number.
- **Classification:** return a set of possible labels. The size of the set shows how uncertain the model is.
- **Language models:** the same idea is used to decide when a model should abstain.

<!-- bottom -->
---

**Check it yourself:** `python prove.py conformal_prediction` · [theorem.py](theorem.py)

**Next theorem:** [The Cramér–Rao bound](../../4_statistics/cramer_rao/README.md)
<!-- /bottom -->
