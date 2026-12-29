# The evidence lower bound (ELBO)

<!-- top -->
[Information theory](../../../README.md#information-theory) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**When a probability is too hard to compute, climb a floor that sits just below it.**

## Statement

Let $`p(x, z)`$ be a joint distribution with a hidden variable $`z`$ on a finite set, and let $`x`$ satisfy $`p(x) > 0`$. For every distribution $`q(z)`$ whose support is contained in that of $`p(z \mid x)`$,

```math
\log p(x) = \underbrace{\mathbb{E}_{q}\left[ \log \frac{p(x, z)}{q(z)} \right]}_{\text{ELBO}(q)} + \mathrm{KL}\big( q(z) \,\|\, p(z \mid x) \big)
```

So $`\text{ELBO}(q) \le \log p(x)`$, with equality if and only if $`q(z) = p(z \mid x)`$.

## Proof

By definition of conditional probability, $`p(x, z) = p(z \mid x) \, p(x)`$. So, wherever $`q(z) > 0`$,

```math
\log p(x) = \log \frac{p(x, z)}{p(z \mid x)} = \log \frac{p(x, z)}{q(z)} + \log \frac{q(z)}{p(z \mid x)}
```

The left side does not depend on $`z`$. Take the average over $`z \sim q`$: the first term becomes the ELBO, and the second becomes the KL divergence.

By [Gibbs' inequality](../gibbs_inequality), the KL is never negative, and is zero only when the two distributions are equal. ∎

**Two terms you can train.** Since $`p(x, z) = p(x \mid z) p(z)`$, the same quantity reads

```math
\text{ELBO}(q) = \mathbb{E}_{q}[\log p(x \mid z)] - \mathrm{KL}\big( q(z) \,\|\, p(z) \big)
```

The first term rewards a good reconstruction, the second keeps $`q`$ near the prior.

![The evidence lower bound (ELBO)](figure.svg)

*The orange curve never crosses the line. It touches it exactly at the true posterior.*

## Code

<!-- code -->
```python
import numpy as np


def elbo(q, joint):
    """joint[z] = p(x, z) for the observed x."""
    return np.sum(q * (np.log(joint) - np.log(q)))


def check(rng):
    for _ in range(5000):
        joint = rng.dirichlet(np.ones(6)) * rng.uniform(0.01, 1)
        q, evidence, posterior = rng.dirichlet(np.ones(6)), joint.sum(), joint / joint.sum()
        gap = np.sum(q * np.log(q / posterior))
        assert np.isclose(np.log(evidence), elbo(q, joint) + gap) and gap >= 0
        assert np.isclose(np.log(evidence), elbo(posterior, joint))
    return "5,000 models: log p(x) = ELBO + KL, and the exact posterior closes the gap"


def breaks(rng):
    """Two linked hidden bits, but a q that treats them as independent."""
    posterior = np.array([[0.45, 0.05], [0.05, 0.45]])
    a, b = np.meshgrid(np.linspace(0.001, 0.999, 400), np.linspace(0.001, 0.999, 400))
    q = np.array([[a * b, a * (1 - b)], [(1 - a) * b, (1 - a) * (1 - b)]])
    gap = np.sum(q * np.log(q / posterior[:, :, None, None]), axis=(0, 1)).min()
    assert gap > 0.3
    return f"q too simple: the best one still leaves a gap of {gap:.2f}"
```
<!-- /code -->

## Where it breaks

The bound is only as good as the family of $`q`$ you allow. If two hidden variables are linked and $`q`$ treats them as independent, a gap remains whatever you do. Two consequences follow: comparing models by their ELBO can reward the one with the smaller gap instead of the better one, and this direction of KL tends to pick one mode and forget the others.

## Where AI uses it

- **Variational autoencoders** maximize this quantity, with a network producing $`q`$.
- **Diffusion models** can be trained on an ELBO with one term per noise level. The popular loss is a reweighted version of it.
- **The EM algorithm** alternates two steps: closing the gap, then raising the floor.

<!-- bottom -->
---

**The proof uses:** [Gibbs' inequality: KL ≥ 0](../../5_information/gibbs_inequality/README.md)

**Check it yourself:** `python prove.py elbo` · [theorem.py](theorem.py)

**Next theorem:** [Softmax maximizes score plus entropy](../../5_information/softmax_max_entropy/README.md)
<!-- /bottom -->
