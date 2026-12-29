# The Johnson–Lindenstrauss lemma

<!-- top -->
[Probability](../../../README.md#probability) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**Squeeze a million dimensions into a few thousand at random, and distances barely move.**

## Statement

Let $`x_1, \dots, x_N`$ be points in $`\mathbb{R}^d`$ with $`N \ge 2`$, let $`0 < \varepsilon < 1`$, and let

```math
k > \frac{2 \ln N}{\varepsilon^2 / 4 - \varepsilon^3 / 6}
```

There is a linear map $`G : \mathbb{R}^d \to \mathbb{R}^k`$ such that, for all $`i, j`$,

```math
(1 - \varepsilon) \lVert x_i - x_j \rVert^2 \le \lVert G x_i - G x_j \rVert^2 \le (1 + \varepsilon) \lVert x_i - x_j \rVert^2
```

The dimension $`k`$ depends on the number of points, not on $`d`$.

## Proof

Draw $`G`$ at random, with independent entries $`\mathcal{N}(0, 1/k)`$.

**One vector.** If $`u`$ is a unit vector, the $`k`$ entries of $`Gu`$ are independent $`\mathcal{N}(0, 1/k)`$. So $`k \lVert Gu \rVert^2`$ is a sum $`S`$ of $`k`$ squared standard Gaussians, for which $`\mathbb{E}[e^{sS}] = (1 - 2s)^{-k/2}`$ when $`s < 1/2`$. The exponential trick used for [Hoeffding's inequality](../hoeffding), with the best $`s`$, gives

```math
\mathbb{P}(S \ge (1 + \varepsilon) k) \le e^{-\frac{k}{2} (\varepsilon - \ln(1 + \varepsilon))} \qquad \mathbb{P}(S \le (1 - \varepsilon) k) \le e^{-\frac{k}{2} (- \varepsilon - \ln(1 - \varepsilon))}
```

Since $`\ln(1 + \varepsilon) \le \varepsilon - \frac{\varepsilon^2}{2} + \frac{\varepsilon^3}{3}`$ and $`\ln(1 - \varepsilon) \le - \varepsilon - \frac{\varepsilon^2}{2}`$, both are at most $`e^{-k (\varepsilon^2/4 - \varepsilon^3/6)}`$.

**All pairs.** Apply this to $`u = (x_i - x_j) / \lVert x_i - x_j \rVert`$ for each of the $`N(N-1)/2`$ pairs of distinct points. The probability that at least one pair fails is at most

```math
N(N - 1) \, e^{-k (\varepsilon^2/4 - \varepsilon^3/6)} < N^2 \cdot N^{-2} = 1
```

So the probability that no pair fails is positive, and a good $`G`$ exists. ∎

**In practice,** one draw can fail. Doubling $`k`$ makes this bound smaller than $`1/N^2`$.

![The Johnson–Lindenstrauss lemma](figure.svg)

*The worst error over all pairs shrinks like 1/√k, and never depends on the starting dimension.*

## Code

<!-- code -->
```python
import math

import numpy as np


def dimension_needed(points, eps):
    return math.floor(2 * math.log(points) / (eps**2 / 4 - eps**3 / 6)) + 1


def worst_distortion(before, after):
    """Largest relative error on the squared distances between all pairs."""
    pairs = np.triu_indices(len(before), 1)
    d0, d1 = (np.sum((X[pairs[0]] - X[pairs[1]]) ** 2, axis=1) for X in (before, after))
    return np.abs(d1 / d0 - 1).max()


def project(X, k, rng):
    return X @ rng.normal(size=(X.shape[1], k)) / math.sqrt(k)


def check(rng):
    X, eps = rng.normal(size=(50, 5000)) * rng.exponential(size=5000), 0.3
    k = dimension_needed(50, eps)
    worst = np.array([worst_distortion(X, project(X, k, rng)) for _ in range(20)])
    assert worst.min() <= eps  # the lemma says that a good projection exists, not that each one is good
    assert worst_distortion(X, project(X, 2 * k, rng)) <= eps  # twice the size: failure below 1 in 2,500
    return f"5,000 → {k} dimensions: {np.sum(worst <= eps)} of 20 random draws keep all 1,225 distances"


def breaks(rng):
    """Keeping k coordinates at random is not a random projection."""
    X = np.eye(5000)[:50]
    kept = X[:, rng.permutation(5000)[:dimension_needed(50, 0.3)]]
    assert worst_distortion(X, kept) == 1
    return "keeping random coordinates instead: some points become identical"
```
<!-- /code -->

## Where it breaks

The projection must **mix** the coordinates. Keeping $`k`$ coordinates at random is cheaper, but if the difference between two points lies in one coordinate, you will probably drop it. The cost in $`\varepsilon`$ is also real: 1% precision needs about 700 times more dimensions than 30%. And only the distances between the chosen points are protected, not those of every possible vector.

## Where AI uses it

- **Vector search:** embeddings can be compressed at random before comparing them.
- **Superposition:** a space of dimension $`k`$ has room for exponentially many almost orthogonal directions. This is one explanation of how networks store more features than they have neurons.
- **Sketching** speeds up least squares and low-rank approximation on huge matrices.

<!-- bottom -->
---

**The proof uses:** [Hoeffding's inequality](../../3_probability/hoeffding/README.md)

**Check it yourself:** `python prove.py johnson_lindenstrauss` · [theorem.py](theorem.py)

**Next theorem:** [The law of large numbers](../../3_probability/law_of_large_numbers/README.md)
<!-- /bottom -->
