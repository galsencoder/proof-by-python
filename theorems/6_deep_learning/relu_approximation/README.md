# ReLU networks fit any continuous curve

<!-- top -->
[Deep learning](../../../README.md#deep-learning) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**You can write down the weights by hand: no training, no luck, just folds in a line.**

## Statement

Let $`f : [0, 1] \to \mathbb{R}`$ satisfy $`|f(x) - f(y)| \le K |x - y|`$ for all $`x, y`$. For every $`n \ge 1`$ there is a network with one hidden layer of $`n`$ ReLU neurons,

```math
g(x) = b + \sum_{i=0}^{n-1} w_i \, \mathrm{relu}\left( x - \frac{i}{n} \right), \qquad \text{with} \quad \max_{x \in [0, 1]} |f(x) - g(x)| \le \frac{K}{2n}
```

More generally, every continuous function on $`[0, 1]`$ can be approximated this way as closely as desired.

## Proof

**Construction.** Let $`s_i`$ be the slope of the line joining the points of the graph of $`f`$ at $`\frac{i}{n}`$ and $`\frac{i+1}{n}`$. Take $`b = f(0)`$, $`w_0 = s_0`$ and $`w_i = s_i - s_{i-1}`$. On $`[\frac{i}{n}, \frac{i+1}{n}]`$ the first $`i + 1`$ neurons are active, so the slope of $`g`$ is $`w_0 + \dots + w_i = s_i`$. Hence $`g`$ is the broken line that meets $`f`$ at every $`\frac{i}{n}`$.

**Error.** Let $`x = \frac{i + t}{n}`$ with $`t \in [0, 1]`$. Then $`g(x) = (1 - t) f(\frac{i}{n}) + t f(\frac{i+1}{n})`$, so

```math
|f(x) - g(x)| \le (1 - t) \left| f(x) - f\left( \tfrac{i}{n} \right) \right| + t \left| f(x) - f\left( \tfrac{i+1}{n} \right) \right| \le (1 - t) \frac{K t}{n} + t \frac{K (1 - t)}{n} = \frac{2 K t (1 - t)}{n} \le \frac{K}{2n}
```

**Any continuous function.** On $`[0, 1]`$, a continuous function is uniformly continuous. For $`\varepsilon > 0`$, choose $`n`$ such that $`|x - y| \le \frac{1}{n}`$ implies $`|f(x) - f(y)| \le \varepsilon`$. The same calculation gives an error of at most $`\varepsilon`$. ∎

![ReLU networks fit any continuous curve](figure.svg)

*Each neuron adds one fold to the line. Ten folds already follow the curve closely.*

## Code

<!-- code -->
```python
import numpy as np


def build(f, n):
    """n hidden ReLUs that match f at 0, 1/n, ..., 1. No training: the weights are computed."""
    knots = np.arange(n) / n
    slopes = n * np.diff(f(np.arange(n + 1) / n))
    weights = np.diff(slopes, prepend=0.0)  # each neuron changes the slope at its knot
    return lambda x: f(np.zeros(1))[0] + np.maximum(x[:, None] - knots, 0) @ weights


def check(rng):
    x, errors = np.linspace(0, 1, 5001), []
    f, slope = lambda t: np.sin(6 * t) + np.abs(t - 0.4), 7.0  # changes at most 7 times faster than t
    for n in (10, 50, 250):
        errors.append(np.abs(build(f, n)(x) - f(x)).max())
        assert errors[-1] <= slope / (2 * n)
    return "largest error with 10, 50, 250 neurons: " + ", ".join(f"{e:.4f}" for e in errors)


def breaks(rng):
    """A jump cannot be followed by a continuous function."""
    x, step = np.linspace(0.49, 0.51, 2001), lambda t: (t >= 0.5).astype(float)
    error = np.abs(build(step, 1000)(x) - step(x)).max()
    assert error > 0.49
    return f"not continuous: a step function, 1,000 neurons, error still {error:.2f}"
```
<!-- /code -->

## Where it breaks

- **Continuity.** A ReLU network is continuous. It must cross a jump of height 1, so its largest error there is at least 1/2, whatever its size.
- **A closed interval.** Outside $`[0, 1]`$, the network continues in a straight line. It does not extrapolate.
- **Existence only.** The theorem does not say that gradient descent finds these weights, nor that the network will be right on new data. In high dimension, the number of neurons needed can be enormous.

## Where AI uses it

- **The reason to trust the architecture,** not the training: if a network fails on a one-dimensional curve, its shape is rarely to blame.
- **ReLU networks are piecewise linear.** Many tools that analyze or verify them start from this fact.
- **Depth** often reaches the same precision with far fewer neurons, because folds multiply from layer to layer.

<!-- bottom -->
---

**Check it yourself:** `python prove.py relu_approximation` · [theorem.py](theorem.py)

**Next theorem:** [The spectral theorem](../../1_linear_algebra/spectral_theorem/README.md)
<!-- /bottom -->
