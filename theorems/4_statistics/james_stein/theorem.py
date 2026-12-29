"""With three or more means to estimate, the obvious estimator is always beaten."""
import numpy as np

TITLE = "The James–Stein paradox"
TITLE_FR = "Le paradoxe de James–Stein"
NEEDS = []


def james_stein(x):
    d = x.shape[-1]
    return (1 - (d - 2) / np.sum(x**2, axis=-1, keepdims=True)) * x


def risks(theta, rng, repeats=200000):
    """Mean squared errors, per coordinate: the obvious estimator, then James–Stein."""
    x = theta + rng.normal(size=(repeats, len(theta)))
    return np.mean((x - theta) ** 2, axis=0), np.mean((james_stein(x) - theta) ** 2, axis=0)


def check(rng):
    results = []
    for size in (0.0, 1.0, 3.0, 10.0):
        obvious, stein = risks(np.full(10, size) / np.sqrt(10), rng)
        assert stein.sum() < obvious.sum()
        results.append(stein.sum())
    return "total error in dimension 10, obvious = 10, James–Stein = " + ", ".join(f"{r:.1f}" for r in results)


def breaks(rng):
    """The total improves, but one particular coordinate can get worse."""
    obvious, stein = risks(np.array([4.0] + [0.0] * 9), rng)
    assert stein.sum() < obvious.sum() and stein[0] > 1.5 * obvious[0]
    return f"a single coordinate can lose: its error goes from {obvious[0]:.1f} to {stein[0]:.1f}"


def figure(ax, rng):
    sizes = np.linspace(0, 12, 25)
    for d, color in ((3, "#b9b2a4"), (10, "#0e0e10"), (30, "#ff6b0a")):
        pairs = [risks(np.eye(d)[0] * s, rng, 20000) for s in sizes]
        ax.plot(sizes, [1 + np.mean(stein - obvious) for obvious, stein in pairs], color=color, label=f"James–Stein, {d} means")
    ax.axhline(1, linestyle="--", color="#0e0e10", linewidth=1.2, label="obvious estimator")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("size of the true vector, ‖θ‖")
    ax.set_ylabel("average squared error")
    ax.legend(loc="lower right")
