# Gibbs' inequality: KL ≥ 0

<!-- top -->
[Information theory](../../../README.md#information-theory) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Believing the wrong distribution always costs something. The cost is zero only when you are right.**

## Statement

Let $`p`$ and $`q`$ be two probability distributions on a finite set, with the convention $`0 \log 0 = 0`$. Define

```math
\mathrm{KL}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)}
```

with value $`+\infty`$ if $`q(x) = 0 < p(x)`$ for some $`x`$. Then $`\mathrm{KL}(p \,\|\, q) \ge 0`$, with equality if and only if $`p = q`$.

## Proof

If the value is $`+\infty`$, there is nothing to prove. Otherwise let $`S`$ be the set where $`p(x) > 0`$. There, $`q(x) > 0`$ too. The logarithm is concave, so by [Jensen's inequality](../../3_probability/jensen),

```math
- \mathrm{KL}(p \,\|\, q) = \sum_{x \in S} p(x) \log \frac{q(x)}{p(x)} \le \log \sum_{x \in S} p(x) \frac{q(x)}{p(x)} = \log \sum_{x \in S} q(x) \le \log 1 = 0
```

**Equality.** Both inequalities must be equalities. The logarithm is strictly concave, so the first one forces $`q(x) / p(x)`$ to be a constant $`c`$ on $`S`$. The second one forces $`q`$ to have total mass 1 on $`S`$, so $`c = 1`$. Then $`q = p`$ on $`S`$, and both are 0 elsewhere. ∎

![Gibbs' inequality: KL ≥ 0](figure.svg)

*Both curves touch zero at the same point and nowhere else. They are not the same curve.*

## Code

<!-- code -->
```python
import numpy as np


def kl(p, q):
    """KL(p ‖ q) in nats. Terms with p = 0 count for nothing."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    seen = p > 0
    with np.errstate(divide="ignore"):
        return np.sum(p[seen] * np.log(p[seen] / q[seen]))


def check(rng):
    pairs = rng.dirichlet(np.ones(8), size=(10000, 2))
    smallest = min(kl(p, q) for p, q in pairs)
    assert smallest > 0
    assert all(abs(kl(p, p)) < 1e-12 for p, _ in pairs[:100])
    return f"10,000 random pairs: the smallest KL is {smallest:.3f}, and KL(p ‖ p) = 0"


def breaks(rng):
    p, r, q = (0.5, 0.5), (0.25, 0.75), (0.1, 0.9)
    assert kl(p, q) > kl(p, r) + kl(r, q) and not np.isclose(kl(p, q), kl(q, p))
    return f"not a distance: straight {kl(p, q):.2f}, with a detour {kl(p, r) + kl(r, q):.2f}"
```
<!-- /code -->

## Where it breaks

KL looks like a distance but is **not one**. It is not symmetric, and a detour can be shorter than the straight line: with $`p = (0.5, 0.5)`$, $`r = (0.25, 0.75)`$ and $`q = (0.1, 0.9)`$, going through $`r`$ costs less than half. The formula with densities needs care too: the differential entropy of a continuous variable can be negative, while KL cannot.

## Where AI uses it

- **Cross-entropy loss** is the entropy of the data plus $`\mathrm{KL}(\text{data} \,\|\, \text{model})`$. The first term does not depend on the model, so training minimizes the KL.
- **The direction matters.** $`\mathrm{KL}(p \,\|\, q)`$ punishes a model $`q`$ that misses part of $`p`$. $`\mathrm{KL}(q \,\|\, p)`$ punishes a model that puts mass where $`p`$ has none.
- **Distillation and alignment** often add a KL term to keep a model close to a reference.

<!-- bottom -->
---

**The proof uses:** [Jensen's inequality](../../3_probability/jensen/README.md)

**Used by:** [The data processing inequality](../../5_information/data_processing/README.md), [The evidence lower bound (ELBO)](../../5_information/elbo/README.md), [Pinsker's inequality](../../5_information/pinsker/README.md), [Softmax maximizes score plus entropy](../../5_information/softmax_max_entropy/README.md), [Shannon's source coding theorem](../../5_information/source_coding/README.md)

**Check it yourself:** `python prove.py gibbs_inequality` · [theorem.py](theorem.py)

**Next theorem:** [The data processing inequality](../../5_information/data_processing/README.md)
<!-- /bottom -->
