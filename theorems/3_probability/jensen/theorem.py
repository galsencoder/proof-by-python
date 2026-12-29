"""A convex function of the average is at most the average of the function."""
import numpy as np

TITLE = "Jensen's inequality"
TITLE_FR = "L'inégalité de Jensen"
NEEDS = []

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


def figure(ax, rng):
    x = np.linspace(0, 3, 200)
    ax.plot(x, np.exp(x), color="#0e0e10", label="exp, convex")
    ends, middle = np.array([0.5, 2.7]), 1.6
    ax.plot(ends, np.exp(ends), "o-", color="#b9b2a4", markersize=9, label="two equally likely values")
    ax.plot([middle, middle], [np.exp(middle), np.exp(ends).mean()], color="#ff6b0a", linewidth=4, label="the Jensen gap")
    ax.text(middle + 0.07, np.exp(middle) - 1, "f(E[X])")
    ax.text(middle - 0.42, np.exp(ends).mean() + 0.5, "E[f(X)]")
    ax.legend()
