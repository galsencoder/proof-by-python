# SGD stops at a noise floor

<!-- top -->
[Calculus and optimization](../../../README.md#calculus-and-optimization) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**A constant learning rate brings you near the minimum, never into it. Halve it to halve the floor.**

## Statement

Let $`f`$ be $`\mu`$-strongly convex with an $`L`$-Lipschitz gradient and minimizer $`x^\star`$. At each step we see a random gradient $`g_k`$ that is right on average, $`\mathbb{E}[g_k \mid x_k] = \nabla f(x_k)`$, with variance $`\mathbb{E}[\lVert g_k - \nabla f(x_k) \rVert^2 \mid x_k] \le \sigma^2`$. For a constant step $`0 < \eta \le 1/L`$,

```math
\mathbb{E} \lVert x_k - x^\star \rVert^2 \le (1 - \eta \mu)^k \lVert x_0 - x^\star \rVert^2 + \frac{\eta \sigma^2}{\mu}
```

## Proof

Write $`d_k = \lVert x_k - x^\star \rVert^2`$. Expand one step and average over the noise of $`g_k`$:

```math
\mathbb{E}[d_{k+1} \mid x_k] \le d_k - 2 \eta \nabla f(x_k)^\top (x_k - x^\star) + \eta^2 \lVert \nabla f(x_k) \rVert^2 + \eta^2 \sigma^2
```

Let $`\Delta = f(x_k) - f(x^\star) \ge 0`$. We need two facts.

- Strong convexity: $`\nabla f(x_k)^\top (x_k - x^\star) \ge \Delta + \frac{\mu}{2} d_k`$.
- One step of size $`1/L`$ cannot go below the minimum: $`f(x^\star) \le f(x_k) - \frac{1}{2L} \lVert \nabla f(x_k) \rVert^2`$, so $`\lVert \nabla f(x_k) \rVert^2 \le 2 L \Delta`$. This is the first step of the [previous proof](../gradient_descent_rate).

Put them in:

```math
\mathbb{E}[d_{k+1} \mid x_k] \le (1 - \eta \mu) d_k - 2 \eta (1 - \eta L) \Delta + \eta^2 \sigma^2 \le (1 - \eta \mu) d_k + \eta^2 \sigma^2
```

because $`\eta L \le 1`$. Repeat this from $`0`$ to $`k`$. The noise terms form a geometric sum, at most $`\eta^2 \sigma^2 / (\eta \mu) = \eta \sigma^2 / \mu`$. ∎

![SGD stops at a noise floor](figure.svg)

*A large step arrives sooner but stops higher. A small step is slower and ends lower.*

## Code

<!-- code -->
```python
import numpy as np


CURVATURES = np.array([1.0, 2.0, 5.0, 10.0])  # so μ = 1 and L = 10


def distances(step, noise, runs, steps, rng, bias=0.0):
    """Average squared distance to the minimum, over many independent runs."""
    x, out = np.full((runs, 4), 3.0), []
    for _ in range(steps):
        gradient = CURVATURES * x + bias + noise / 2 * rng.normal(size=x.shape)  # E‖noise‖² = noise²
        x = x - step * gradient
        out.append(np.mean(np.sum(x**2, axis=1)))
    return np.array(out)


def bound(step, noise, steps):
    return (1 - step) ** np.arange(1, steps + 1) * 36 + step * noise**2


def check(rng):
    for step in (0.1, 0.03, 0.01):
        measured = distances(step, 2.0, 2000, 500, rng)
        assert np.all(measured <= 1.05 * bound(step, 2.0, 500))
    return f"3 step sizes under the bound; at step 0.01 the floor is {measured[-50:].mean():.3f}"


def breaks(rng):
    measured = distances(0.01, 2.0, 2000, 2000, rng, bias=1.0)[-1]
    limit = bound(0.01, 2.0, 2000)[-1]
    assert measured > 10 * limit
    return f"biased gradients: stuck at {measured:.2f}, far above the bound {limit:.2f}"
```
<!-- /code -->

## Where it breaks

The gradient must be right **on average**. If each gradient carries the same small error, SGD converges to the wrong point, and a smaller step does not help. This can come from badly shuffled data, from clipping, or from compressing gradients carelessly.

## Where AI uses it

- **Learning rate decay:** the sudden drop in loss after a decay is the noise floor going down.
- **Batch size:** a batch $`B`$ times larger divides $`\sigma^2`$ by $`B`$, as dividing the step does for the floor.
- **Averaging weights** along training also reduces this noise.

<!-- bottom -->
---

**The proof uses:** [Gradient descent converges in 1/k](../../2_optimization/gradient_descent_rate/README.md)

**Check it yourself:** `python prove.py sgd_noise_floor` · [theorem.py](theorem.py)

**Next theorem:** [The step size limit, 2 / λmax](../../2_optimization/step_size_limit/README.md)
<!-- /bottom -->
