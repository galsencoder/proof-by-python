# Softmax maximizes score plus entropy

<!-- top -->
[Information theory](../../../README.md#information-theory) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Softmax is not an arbitrary formula. It is the exact answer to a simple question.**

## Statement

Let $`s \in \mathbb{R}^n`$ be scores and $`T > 0`$ a temperature. Among all probability vectors $`p`$, the function

```math
F(p) = \sum_i p_i s_i + T \, H(p), \qquad H(p) = - \sum_i p_i \log p_i
```

has a unique maximizer

```math
p_i^\star = \frac{e^{s_i / T}}{\sum_j e^{s_j / T}}
```

and its maximum is $`T \log \sum_j e^{s_j / T}`$.

## Proof

Let $`Z = \sum_j e^{s_j / T}`$, so that $`p_i^\star = e^{s_i / T} / Z`$, which means $`s_i = T \log p_i^\star + T \log Z`$. Replace $`s_i`$ in $`F`$, for any probability vector $`p`$:

```math
F(p) = T \sum_i p_i \log p_i^\star + T \log Z - T \sum_i p_i \log p_i = T \log Z - T \, \mathrm{KL}(p \,\|\, p^\star)
```

By [Gibbs' inequality](../gibbs_inequality), the KL divergence is never negative, and it is zero only when $`p = p^\star`$. So $`F(p) \le T \log Z`$, with equality only at $`p^\star`$. ∎

No derivative was needed.

![Softmax maximizes score plus entropy](figure.svg)

*The same scores at three temperatures: from almost certain to almost uniform.*

## Code

<!-- code -->
```python
import numpy as np


def softmax(scores, temperature):
    z = np.exp((scores - scores.max()) / temperature)
    return z / z.sum()


def objective(p, scores, temperature):
    """Average score + temperature × entropy."""
    return p @ scores - temperature * np.sum(p * np.log(np.maximum(p, 1e-300)), axis=-1)


def check(rng):
    for temperature in (0.2, 1.0, 5.0):
        for _ in range(100):
            scores = rng.normal(size=7)
            best = objective(softmax(scores, temperature), scores, temperature)
            assert np.isclose(best, temperature * np.log(np.sum(np.exp(scores / temperature))))
            assert np.all(objective(rng.dirichlet(np.ones(7), size=1000), scores, temperature) <= best)
    return "300 score vectors × 1,000 rivals: softmax is never beaten"


def breaks(rng):
    """At temperature 0 with a tie, the best distribution is no longer unique."""
    scores = np.array([2.0, 2.0, 0.0])
    first, second = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    assert objective(first, scores, 0) == objective(second, scores, 0) == 2
    nearly = [softmax(scores + [e, 0, 0], 1e-3)[0] for e in (-0.01, 0.01)]
    return f"near temperature 0: moving one score by 0.02 moves its probability from {nearly[0]:.0%} to {nearly[1]:.0%}"
```
<!-- /code -->

## Where it breaks

At $`T = 0`$, only the average score is left. If two choices are tied, every mix of them is optimal, and the maximizer is no longer unique. Just above 0, the answer is unique but fragile: a tiny change in the scores moves almost all the probability. This is one reason why "temperature 0" does not always give identical answers in practice.

## Where AI uses it

- **Sampling from a language model:** the temperature is exactly this $`T`$.
- **Attention** weights are a softmax of the scores between a query and the keys.
- **Entropy-regularized reinforcement learning** maximizes this same objective, and finds softmax policies.
- **Statistical physics** calls it the Boltzmann distribution.

<!-- bottom -->
---

**The proof uses:** [Gibbs' inequality: KL ≥ 0](../../5_information/gibbs_inequality/README.md)

**Check it yourself:** `python prove.py softmax_max_entropy` · [theorem.py](theorem.py)

**Next theorem:** [Shannon's source coding theorem](../../5_information/source_coding/README.md)
<!-- /bottom -->
