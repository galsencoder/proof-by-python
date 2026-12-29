"""On a convex function, every local minimum is global."""
import numpy as np

TITLE = "Convex: every local minimum is global"
TITLE_FR = "Convexe : tout minimum local est global"
NEEDS = []


def descend(gradient, x, step, steps):
    for _ in range(steps):
        x = x - step * gradient(x)
    return x


def check(rng):
    """Logistic regression with a small penalty: 20 random starts, one answer."""
    X, y = rng.normal(size=(80, 3)), rng.choice([-1.0, 1.0], size=80)
    loss = lambda w: np.mean(np.logaddexp(0, -y * (X @ w))) + 0.05 * w @ w
    gradient = lambda w: -X.T @ (y / (1 + np.exp(y * (X @ w)))) / 80 + 0.1 * w
    ends = [loss(descend(gradient, rng.normal(size=3) * 10, 1.0, 500)) for _ in range(20)]
    assert np.ptp(ends) < 1e-12
    return f"20 random starts reach the same loss, up to {np.ptp(ends):.0e}"


def breaks(rng):
    f = lambda x: (x**2 - 1) ** 2 + 0.3 * x
    gradient = lambda x: 4 * x * (x**2 - 1) + 0.3
    left, right = descend(gradient, -2.0, 0.01, 5000), descend(gradient, 2.0, 0.01, 5000)
    assert f(right) - f(left) > 0.5
    return f"not convex: two starts end at {f(left):.2f} and {f(right):.2f}"


def figure(ax, rng):
    x = np.linspace(-1.6, 1.6, 300)
    ax.plot(x, (x**2 - 1) ** 2 + 0.3 * x, color="#0e0e10", label="not convex")
    ax.plot(x, 0.8 * (x - 0.2) ** 2 + 1.6, color="#b9b2a4", label="convex")
    ax.plot(0.2, 1.6, "o", color="#ff6b0a", markersize=10)
    for start in (-1.5, 1.5):
        end = descend(lambda t: 4 * t * (t**2 - 1) + 0.3, start, 0.01, 5000)
        ax.plot(end, (end**2 - 1) ** 2 + 0.3 * end, "o", color="#ff6b0a", markersize=10)
    ax.plot([], [], "o", color="#ff6b0a", label="where descent stops")
    ax.legend(loc="upper center")
