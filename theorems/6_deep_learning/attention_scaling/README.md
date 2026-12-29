# Why attention divides by √d

<!-- top -->
[Deep learning](../../../README.md#deep-learning) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**One small square root in the Transformer formula keeps attention from becoming all or nothing.**

## Statement

Let $`q, k \in \mathbb{R}^d`$ have $`2d`$ independent coordinates, all with mean 0 and variance 1. Then

```math
\mathbb{E}[q^\top k] = 0, \qquad \mathrm{Var}(q^\top k) = d, \qquad \mathrm{Var}\left( \frac{q^\top k}{\sqrt{d}} \right) = 1
```

## Proof

Write $`q^\top k = \sum_{i=1}^d q_i k_i`$. By independence, $`\mathbb{E}[q_i k_i] = \mathbb{E}[q_i] \mathbb{E}[k_i] = 0`$, and

```math
\mathrm{Var}(q_i k_i) = \mathbb{E}[q_i^2 k_i^2] = \mathbb{E}[q_i^2] \, \mathbb{E}[k_i^2] = 1
```

The $`d`$ terms are independent, so their variances add up to $`d`$. Dividing by $`\sqrt{d}`$ divides the variance by $`d`$. ∎

**Why it matters.** The derivative of a softmax output $`a = \mathrm{softmax}(z)`$ is

```math
\frac{\partial a_i}{\partial z_j} = \begin{cases} a_i (1 - a_i) & i = j \\ - a_i a_j & i \ne j \end{cases}
```

When the scores are large, one weight is close to 1 and the others are close to 0. All these derivatives are then close to 0, and almost no gradient passes.

![Why attention divides by √d](figure.svg)

*Without the division, one key takes almost everything as the dimension grows.*

## Code

<!-- code -->
```python
import numpy as np


def softmax(z):
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def attention(d, scale, rng, keys=16, repeats=500):
    """Average weight of the strongest key, for random queries and keys."""
    scores = np.einsum("rkd,rd->rk", rng.normal(size=(repeats, keys, d)), rng.normal(size=(repeats, d)))
    return softmax(scores / scale).max(axis=1).mean()


def check(rng):
    for d in (4, 64, 1024):
        products = np.sum(rng.choice([-1.0, 1.0], size=(10000, d)) * rng.normal(size=(10000, d)), axis=1)
        assert abs(products.var() / d - 1) < 0.06
    raw, scaled = attention(1024, 1, rng), attention(1024, 32, rng)
    assert raw > 0.9 and scaled < 0.35
    return f"variance = d; strongest of 16 weights at d = 1,024: {raw:.0%} raw, {scaled:.0%} divided by √d"


def breaks(rng):
    """If the key is correlated with the query, the scores grow like d, and √d is not enough."""
    q = rng.normal(size=(500, 1024))
    scores = np.einsum("rkd,rd->rk", rng.normal(size=(500, 16, 1024)), q)
    scores[:, 0] = np.sum(q * (0.5 * q + np.sqrt(0.75) * rng.normal(size=q.shape)), axis=1)
    weight = softmax(scores / 32)[:, 0].mean()
    assert weight > 0.99
    return f"a key correlated at 0.5 with the query still takes {weight:.1%} of the weight"
```
<!-- /code -->

## Where it breaks

The calculation assumes **independent** coordinates, as at initialization. If a key is correlated with the query, the score grows like $`d`$ and not like $`\sqrt{d}`$, so attention becomes sharp again. In a trained network this can be useful: it lets attention focus. But scores can also grow out of control during training.

## Where AI uses it

- **Every Transformer** divides by $`\sqrt{d}`$, where $`d`$ is the dimension of one head.
- **QK-normalization** normalizes queries and keys, to keep scores bounded even after training.
- **The same reasoning** sets the size of initial weights. See [He initialization](../he_initialization).

<!-- bottom -->
---

**Check it yourself:** `python prove.py attention_scaling` · [theorem.py](theorem.py)

**Next theorem:** [Diffusion: jump to any noise level](../../6_deep_learning/diffusion_closed_form/README.md)
<!-- /bottom -->
