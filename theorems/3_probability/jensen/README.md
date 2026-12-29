# Jensen's inequality

<!-- top -->
[Probability](../../../README.md#probability) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Average first or transform first? For a convex function, the order costs you, always in the same direction.**

## Statement

Let $`X`$ be a real random variable with a finite mean, and $`\varphi : \mathbb{R} \to \mathbb{R}`$ a convex function. Then

```math
\varphi(\mathbb{E}[X]) \le \mathbb{E}[\varphi(X)]
```

where the right side may be $`+\infty`$. The same holds for a convex function on an interval that contains the values of $`X`$. For a concave function, the inequality is reversed.

## Proof

Let $`m = \mathbb{E}[X]`$. A convex function has a **supporting line** at $`m`$: there is a slope $`a`$ such that, for every $`x`$,

```math
\varphi(x) \ge \varphi(m) + a (x - m)
```

(If $`\varphi`$ is differentiable, this is the tangent.) Replace $`x`$ by $`X`$ and take the expectation. The last term becomes $`a(\mathbb{E}[X] - m) = 0`$, so $`\mathbb{E}[\varphi(X)] \ge \varphi(m)`$. ∎

On an interval, the only delicate case is when $`m`$ is an endpoint. Then $`X = m`$ almost surely, and both sides are equal.

**Equality.** If $`\varphi`$ is strictly convex, the line touches the curve only at $`m`$. When both sides are finite, equality then forces $`X`$ to be constant.

![Jensen's inequality](figure.svg)

*The chord between two points of a convex curve is above the curve. The orange segment is the gap.*

## Code

<!-- code -->
```python
import numpy as np


CONVEX = {"x²": np.square, "exp": np.exp, "|x|": np.abs, "−log": lambda x: -np.log(x), "x log x": lambda x: x * np.log(x)}


def gap(f, values, weights):
    """E[f(X)] − f(E[X]) for a random variable with finitely many values."""
    return weights @ f(values) - f(weights @ values)


def check(rng):
    smallest = np.inf
    for f in CONVEX.values():
        for _ in range(1000):
            values, weights = rng.uniform(0.1, 5, size=6), rng.dirichlet(np.ones(6))
            smallest = min(smallest, gap(f, values, weights))
    assert smallest > -1e-12
    return "5 convex functions × 1,000 distributions: the gap is never negative"


def breaks(rng):
    g = gap(np.sin, np.array([0, np.pi]), np.array([0.5, 0.5]))
    assert np.isclose(g, -1)
    return "not convex: with sin, the gap can be −1"
```
<!-- /code -->

## Where it breaks

Convexity is needed. The sine is not convex: with $`X`$ equal to $`0`$ or $`\pi`$ with equal chances, $`\sin(\mathbb{E}[X]) = 1`$ but $`\mathbb{E}[\sin X] = 0`$. A common practical trap: the exponential of an average log-likelihood is not the average likelihood.

## Where AI uses it

- **KL divergence is never negative**, and this drives the training of most probabilistic models. See [Gibbs' inequality](../../5_information/gibbs_inequality).
- **Ensembles:** the squared error of the averaged prediction is at most the average squared error of the models.
- **Variational bounds** such as the [ELBO](../../5_information/elbo) are often derived with this inequality.

<!-- bottom -->
---

**Used by:** [Gibbs' inequality: KL ≥ 0](../../5_information/gibbs_inequality/README.md)

**Check it yourself:** `python prove.py jensen` · [theorem.py](theorem.py)

**Next theorem:** [The Johnson–Lindenstrauss lemma](../../3_probability/johnson_lindenstrauss/README.md)
<!-- /bottom -->
