"""Gradient descent on a smooth convex function: the error shrinks like 1/k."""
import numpy as np

TITLE = "Gradient descent converges in 1/k"
TITLE_FR = "La descente de gradient converge en 1/k"
NEEDS = ["local_is_global"]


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


def figure(ax, rng):
    curvatures, x, k = np.logspace(-4, 0, 30), np.ones(30), np.arange(1, 2001)
    ax.loglog(k, 30 / (2 * k), color="#b9b2a4", label="the bound, L‖x₀ − x*‖² / 2k")
    ax.loglog(k, errors(curvatures, x, 2000), color="#ff6b0a", label="gradient descent")
    ax.set_xlabel("step k")
    ax.set_ylabel("f(xₖ) − f*")
    ax.legend()
