# Gradient descent converges in 1/k

<!-- top -->
[Calculus and optimization](../../../README.md#calculus-and-optimization) · [All theorems](../../../README.md) · [Français](README.fr.md)
<!-- /top -->

**On a smooth convex function, ten times more steps guarantee an error bound ten times smaller.**

## Statement

Let $`f : \mathbb{R}^n \to \mathbb{R}`$ be convex and differentiable, with an $`L`$-Lipschitz gradient, and let $`x^\star`$ be a minimizer. Gradient descent $`x_{k+1} = x_k - \frac{1}{L} \nabla f(x_k)`$ satisfies, for every $`k \ge 1`$,

```math
f(x_k) - f(x^\star) \le \frac{L \lVert x_0 - x^\star \rVert^2}{2k}
```

## Proof

Write $`g = \nabla f(x)`$ and $`x^+ = x - g / L`$.

**Each step goes down.** A function with an $`L`$-Lipschitz gradient lies below a parabola: $`f(y) \le f(x) + g^\top (y - x) + \frac{L}{2} \lVert y - x \rVert^2`$. With $`y = x^+`$,

```math
f(x^+) \le f(x) - \frac{1}{2L} \lVert g \rVert^2
```

**Each step gets closer.** By convexity ([a convex function lies above its tangents](../local_is_global)), $`f(x) \le f(x^\star) + g^\top (x - x^\star)`$. Combine both, then complete the square:

```math
f(x^+) - f(x^\star) \le g^\top (x - x^\star) - \frac{1}{2L} \lVert g \rVert^2 = \frac{L}{2} \Big( \lVert x - x^\star \rVert^2 - \lVert x^+ - x^\star \rVert^2 \Big)
```

**Add up.** Summing over the first $`k`$ steps, the right side telescopes to at most $`\frac{L}{2} \lVert x_0 - x^\star \rVert^2`$. Since $`f(x_i)`$ never increases, the left side is at least $`k \, (f(x_k) - f(x^\star))`$. Divide by $`k`$. ∎

![Gradient descent converges in 1/k](figure.svg)

*Both axes are logarithmic. The bound is a straight line, and the descent stays below it.*

## Code

<!-- code -->
```python
import numpy as np


def errors(curvatures, x, steps):
    """f(x) = half the sum of curvature × x², whose minimum is 0. Step size 1/L."""
    L, values = curvatures.max(), []
    for _ in range(steps):
        x = x - curvatures * x / L
        values.append(0.5 * np.sum(curvatures * x**2))
    return np.array(values)


def check(rng):
    k, tightest = np.arange(1, 1001), 0
    for _ in range(50):
        curvatures, x = 10 ** rng.uniform(-5, 1, size=20), rng.normal(size=20)
        bound = curvatures.max() * np.sum(x**2) / (2 * k)
        ratio = errors(curvatures, x, 1000) / bound
        assert ratio.max() <= 1
        tightest = max(tightest, ratio.max())
    return f"50 problems × 1,000 steps, all under the bound (at most {tightest:.0%} of it)"


def breaks(rng):
    x = 0.3  # f(x) = |x| has slope ±1 everywhere except at 0
    for _ in range(1001):
        x = x - 1.0 * np.sign(x)
    assert abs(x) > 0.29
    return f"not smooth: on |x| with step 1, still at {x:.1f} after 1,001 steps"
```
<!-- /code -->

## Where it breaks

Smoothness is essential. On $`f(x) = |x|`$, the slope never gets small, so a constant step jumps over the minimum forever. For such functions the step must shrink, and the guarantee drops to $`1/\sqrt{k}`$.

## Where AI uses it

- **A baseline for every optimizer.** Nesterov's method improves $`1/k`$ to $`1/k^2`$ on the same problems, and no method using only gradients can do fundamentally better in the worst case.
- **The step** $`1/L`$: this is where the advice "lower the learning rate when curvature is high" comes from. See [the step size limit](../step_size_limit).

<!-- bottom -->
---

**The proof uses:** [Convex: every local minimum is global](../../2_optimization/local_is_global/README.md)

**Used by:** [SGD stops at a noise floor](../../2_optimization/sgd_noise_floor/README.md)

**Check it yourself:** `python prove.py gradient_descent_rate` · [theorem.py](theorem.py)

**Next theorem:** [SGD stops at a noise floor](../../2_optimization/sgd_noise_floor/README.md)
<!-- /bottom -->
