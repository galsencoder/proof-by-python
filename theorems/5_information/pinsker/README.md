# Pinsker's inequality

<!-- top -->
[Information theory](../../../README.md#information-theory) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**If two models have a small KL divergence, no yes-or-no question can tell them apart easily.**

## Statement

Let $`p`$ and $`q`$ be two probability distributions on a finite set. Their **total variation** is the largest difference between the probabilities they give to the same event:

```math
\mathrm{TV}(p, q) = \max_A |p(A) - q(A)| = \frac{1}{2} \sum_x |p(x) - q(x)|
```

With $`\mathrm{KL}`$ measured in nats,

```math
\mathrm{TV}(p, q) \le \sqrt{\frac{\mathrm{KL}(p \,\|\, q)}{2}}
```

## Proof

If the KL is infinite or $`p = q`$, the claim is clear. Otherwise $`q(x) > 0`$ wherever $`p(x) > 0`$.

**The best event.** Let $`A`$ be the set where $`p(x) > q(x)`$, and write $`a = p(A)`$ and $`b = q(A)`$. The sum of $`p(x) - q(x)`$ over $`A`$ is $`a - b`$, and over the complement it is $`-(a - b)`$. No event does better than $`A`$, so both formulas for the total variation give $`a - b`$. Here $`0 < b < a \le 1`$ and $`b < 1`$.

**Reduce to a coin.** Split the sum that defines the KL between $`A`$ and its complement $`B`$. Writing $`p_A`$ for the distribution $`p`$ restricted to $`A`$ and rescaled,

```math
\mathrm{KL}(p \,\|\, q) = a \log \frac{a}{b} + (1 - a) \log \frac{1 - a}{1 - b} + a \, \mathrm{KL}(p_A \,\|\, q_A) + (1 - a) \, \mathrm{KL}(p_B \,\|\, q_B)
```

where the terms with a factor $`1 - a = 0`$ are zero. The last two terms are never negative, by [Gibbs' inequality](../gibbs_inequality). So it is enough to prove the claim for a coin.

**The coin.** Fix $`a`$. For $`t \in (0, 1)`$, let

```math
h(t) = a \log \frac{a}{t} + (1 - a) \log \frac{1 - a}{1 - t} - 2 (a - t)^2
```

When $`a < 1`$, $`h(a) = 0`$, and for every $`t`$,

```math
h'(t) = (t - a) \left( \frac{1}{t (1 - t)} - 4 \right)
```

Since $`t (1 - t) \le \frac{1}{4}`$, the second factor is never negative. So $`h`$ decreases before $`a`$ and $`h(b) \ge h(a) = 0`$. When $`a = 1`$, the same derivative shows that $`h`$ decreases on $`(0, 1)`$ towards the limit 0, so again $`h(b) \ge 0`$.

In both cases $`\mathrm{KL}(p \,\|\, q) \ge 2 (a - b)^2 = 2 \, \mathrm{TV}(p, q)^2`$. ∎

![Pinsker's inequality](figure.svg)

*Every pair is below the curve. Beyond KL = 2, the bound says nothing, since the total variation is at most 1.*

## Code

<!-- code -->
```python
import numpy as np


def kl(p, q):
    seen = p > 0
    return np.sum(p[seen] * np.log(p[seen] / q[seen]))


def total_variation(p, q):
    """The largest disagreement between p and q about the probability of any event."""
    return 0.5 * np.abs(p - q).sum()


def check(rng):
    tightest = 0
    for _ in range(10000):
        p, q = rng.dirichlet(np.full(6, rng.uniform(0.3, 3)), size=2)
        ratio = total_variation(p, q) / np.sqrt(kl(p, q) / 2)
        assert ratio <= 1
        tightest = max(tightest, ratio)
    p, q = np.array([0.5, 0.5]), np.array([0.501, 0.499])
    near = total_variation(p, q) / np.sqrt(kl(p, q) / 2)
    assert near > 0.9999
    return f"10,000 random pairs reach {tightest:.0%} of the bound, a nearly fair coin {near:.2%}"


def breaks(rng):
    """The converse is false: distributions that almost agree can have a huge KL."""
    p, q = np.array([0.99, 0.01]), np.array([1 - 1e-300, 1e-300])
    assert total_variation(p, q) < 0.011 and kl(p, q) > 6
    return f"no converse: they differ by {total_variation(p, q):.0%} at most, yet KL = {kl(p, q):.1f}"
```
<!-- /code -->

## Where it breaks

- **There is no converse.** If $`q`$ gives almost no chance to something that $`p`$ does 1% of the time, the two distributions agree within 1% on every event, and the KL can still be as large as you want.
- **The bound becomes empty** when the KL is above 2, because the total variation never exceeds 1.
- **Units matter.** With logarithms in base 2, the KL must first be multiplied by $`\ln 2`$.

## Where AI uses it

- **Reinforcement learning:** TRPO turns a bound on the total variation between two policies into a bound on their KL, which is easier to control.
- **Distillation:** a student with a small KL to its teacher gives nearly the same probability to every set of answers.
- **Lower bounds in learning theory:** if two worlds produce data with a small KL, no algorithm can reliably tell them apart.

<!-- bottom -->
---

**The proof uses:** [Gibbs' inequality: KL ≥ 0](../../5_information/gibbs_inequality/README.md)

**Check it yourself:** `python prove.py pinsker` · [theorem.py](theorem.py)

**Next theorem:** [Softmax maximizes score plus entropy](../../5_information/softmax_max_entropy/README.md)
<!-- /bottom -->
