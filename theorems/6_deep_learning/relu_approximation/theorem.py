"""One hidden layer of ReLUs can draw any continuous curve. Here is how to build it."""
import numpy as np

TITLE = "ReLU networks fit any continuous curve"
TITLE_FR = "Les réseaux ReLU suivent toute courbe continue"
NEEDS = []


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


def figure(ax, rng):
    x, f = np.linspace(0, 1, 500), lambda t: np.sin(6 * t) + np.abs(t - 0.4)
    ax.plot(x, f(x), color="#0e0e10", label="the function")
    ax.plot(x, build(f, 4)(x), color="#b9b2a4", label="4 neurons")
    ax.plot(x, build(f, 10)(x), color="#ff6b0a", label="10 neurons")
    ax.legend()
