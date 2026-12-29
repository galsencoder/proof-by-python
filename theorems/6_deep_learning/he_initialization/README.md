# He initialization

<!-- top -->
[Deep learning](../../../README.md#deep-learning) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Start with weights a little too small and the signal dies. A little too large and it explodes.**

## Statement

Let $`h \in \mathbb{R}^n`$ be a layer before activation, and let $`y = W \mathrm{relu}(h)`$ be the next one. Assume the weights $`W_{ij}`$ are independent, independent of $`h`$, with a symmetric distribution and variance $`2/n`$. If each coordinate of $`h`$ has a symmetric distribution and $`\mathbb{E}[h_j^2] = v`$, then for every $`i`$, $`y_i`$ also has a symmetric distribution and

```math
\mathbb{E}[y_i^2] = v
```

So the mean square stays the same through any number of layers.

## Proof

Fix $`i`$. The weights have mean 0, and they are independent of each other and of $`h`$. When we square the sum, the cross terms have mean 0:

```math
\mathbb{E}[y_i^2] = \sum_{j=1}^n \mathbb{E}[W_{ij}^2] \, \mathbb{E}[\mathrm{relu}(h_j)^2] = \frac{2}{n} \sum_{j=1}^n \mathbb{E}[\mathrm{relu}(h_j)^2]
```

Since $`h_j`$ is symmetric, its positive and negative halves carry the same energy, and ReLU keeps only the first one:

```math
\mathbb{E}[\mathrm{relu}(h_j)^2] = \frac{1}{2} \mathbb{E}[h_j^2] = \frac{v}{2}
```

Together, $`\mathbb{E}[y_i^2] = \frac{2}{n} \cdot n \cdot \frac{v}{2} = v`$.

**The next layer.** Changing the sign of row $`i`$ of $`W`$ does not change its distribution, and it turns $`y_i`$ into $`-y_i`$. So $`y_i`$ is symmetric, and the same argument applies to the next layer. ∎

![He initialization](figure.svg)

*The axis is logarithmic. With variance 1/n, the energy is divided by two at each layer.*

## Code

<!-- code -->
```python
import numpy as np


def energies(variance, rng, depth=20, width=256, residual=False):
    """Mean square of each layer, starting from an input of mean square 1."""
    h, out = rng.choice([-1.0, 1.0], size=width), []
    for _ in range(depth):
        step = np.sqrt(variance / width) * rng.normal(size=(width, width)) @ np.maximum(h, 0)
        h = h + step if residual else step
        out.append(np.mean(h**2))
    return np.array(out)


def check(rng):
    runs = np.mean([energies(2.0, rng) for _ in range(40)], axis=0)
    assert np.all((runs > 0.7) & (runs < 1.4))
    return f"variance 2/n: energy {runs[-1]:.2f} after 20 layers (it started at 1)"


def breaks(rng):
    small = np.mean([energies(1.0, rng)[-1] for _ in range(20)])
    residual = np.mean([energies(2.0, rng, residual=True)[-1] for _ in range(20)])
    assert small < 1e-4 and residual > 1e5
    return f"after 20 layers: {small:.0e} with variance 1/n, {residual:.0e} with residual connections"
```
<!-- /code -->

## Where it breaks

- **The factor 2 belongs to ReLU.** With variance $`1/n`$, the energy is halved at every layer: a million times smaller after 20 layers.
- **Residual connections** change the calculation. With $`h + W \mathrm{relu}(h)`$ and variance $`2/n`$, the energy doubles at every layer. The branch must be scaled down or normalized.
- **It is an average.** In a network that is narrow and very deep, a single draw can be far from it.

## Where AI uses it

- **The default choice** for deep ReLU networks, from the paper that made very deep vision networks trainable from scratch.
- **Gradients** follow the same rule in the other direction, with the number of outputs instead of inputs.
- **Transformers** often shrink the initial weights of their residual branches when there are more layers, for the reason given above.

<!-- bottom -->
---

**Check it yourself:** `python prove.py he_initialization` · [theorem.py](theorem.py)

**Next theorem:** [Self-attention ignores word order](../../6_deep_learning/permutation_equivariance/README.md)
<!-- /bottom -->
