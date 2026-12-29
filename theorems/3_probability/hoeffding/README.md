# Hoeffding's inequality

<!-- top -->
[Probability](../../../README.md#probability) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**For bounded quantities, the chance of a large error falls exponentially fast.**

## Statement

Let $`X_1, \dots, X_n`$ be independent, with the same mean $`\mu`$ and values in $`[a, b]`$. For every $`\varepsilon > 0`$,

```math
\mathbb{P}\big( |\bar{X}_n - \mu| \ge \varepsilon \big) \le 2 \exp\left( - \frac{2 n \varepsilon^2}{(b - a)^2} \right)
```

## Proof

**One variable (Hoeffding's lemma).** Let $`\psi(s) = \log \mathbb{E}[e^{s(X - \mu)}]`$. Then $`\psi(0) = 0`$ and $`\psi'(0) = \mathbb{E}[X - \mu] = 0`$. Its second derivative $`\psi''(s)`$ is the variance of $`X`$ under a reweighted distribution, with weights proportional to $`e^{sX}`$. A variable in $`[a, b]`$ is at most $`(b - a)/2`$ away from the middle of the interval, so its variance is at most $`(b - a)^2 / 4`$. By Taylor's formula,

```math
\psi(s) \le \frac{s^2 (b - a)^2}{8}
```

**The sum.** For $`s > 0`$, apply Markov's inequality to $`e^{s \sum (X_i - \mu)}`$, then use independence:

```math
\mathbb{P}(\bar{X}_n - \mu \ge \varepsilon) \le e^{-s n \varepsilon} \prod_{i=1}^n \mathbb{E}\big[ e^{s(X_i - \mu)} \big] \le \exp\left( - s n \varepsilon + \frac{n s^2 (b - a)^2}{8} \right)
```

**The best** $`s`$ is $`4 \varepsilon / (b - a)^2`$, which gives $`\exp(-2 n \varepsilon^2 / (b - a)^2)`$. The same argument on $`-X_i`$ covers the other side, hence the factor 2. ∎

![Hoeffding's inequality](figure.svg)

*The bound is above the truth, but it falls at the same kind of speed: exponentially.*

## Code

<!-- code -->
```python
import math

import numpy as np


def bound(n, eps, width=1.0):
    return 2 * math.exp(-2 * n * eps**2 / width**2)


def samples_needed(eps, delta):
    """Test examples needed to know an accuracy within ± eps with probability 1 − delta."""
    return math.ceil(math.log(2 / delta) / (2 * eps**2))


def check(rng):
    for p in (0.5, 0.9, 0.99):
        for n in (20, 100, 500):
            means = rng.binomial(n, p, size=100000) / n
            for eps in (0.05, 0.1, 0.2):
                assert np.mean(np.abs(means - p) >= eps - 1e-12) <= bound(n, eps)
    return f"27 cases under the bound; ±1% at 95% needs {samples_needed(0.01, 0.05):,} examples"


def breaks(rng):
    """A lottery pays 1,000 once in 1,000. Guessing the range from the data gives false certainty."""
    tickets = 1000.0 * (rng.random((20000, 100)) < 0.001)  # true mean: 1
    certain_and_wrong = np.mean(np.ptp(tickets, axis=1) == 0)  # observed range 0, so "error 0"
    assert certain_and_wrong > 0.85
    return f"range guessed from the data: certain and wrong {certain_and_wrong:.0%} of the time"
```
<!-- /code -->

## Where it breaks

The interval $`[a, b]`$ must be **known in advance**. If you read it from the data, rare large values are invisible until they appear. In the lottery example, nine samples of 100 tickets out of ten contain only zeros, and the formula would announce an error of exactly zero. The test examples must also be independent of the model: choosing the best of many models on the same test set breaks the guarantee.

## Where AI uses it

- **How big should a test set be?** To know an accuracy within ±1% with 95% confidence, this bound asks for 18,445 examples. To halve the error, take four times more.
- **Learning theory:** the first bounds on generalization combine this inequality with a union bound.
- **Bandits:** the UCB algorithm explores according to exactly this kind of error bar.

<!-- bottom -->
---

**Used by:** [The Johnson–Lindenstrauss lemma](../../3_probability/johnson_lindenstrauss/README.md)

**Check it yourself:** `python prove.py hoeffding` · [theorem.py](theorem.py)

**Next theorem:** [Jensen's inequality](../../3_probability/jensen/README.md)
<!-- /bottom -->
