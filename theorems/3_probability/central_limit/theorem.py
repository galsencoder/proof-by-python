"""Sums of small independent effects look Gaussian, if the variance is finite."""
import math

import numpy as np

TITLE = "The central limit theorem"
TITLE_FR = "Le théorème central limite"
NEEDS = []


def bell(x):
    """Cumulative distribution of the standard Gaussian."""
    return np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x])


def distance_to_bell(n, rng, repeats=20000):
    """Largest gap between the law of the normalized average and the Gaussian."""
    z = np.sort((rng.gamma(n, size=repeats) - n) / math.sqrt(n))  # a sum of n exponentials is a gamma
    return np.abs(np.arange(1, repeats + 1) / repeats - bell(z)).max()


def check(rng):
    gaps = [distance_to_bell(n, rng) for n in (1, 10, 100, 1000)]
    assert gaps[0] > 0.1 and gaps[-1] < 0.015
    return "distance to the bell: " + " → ".join(f"{g:.3f}" for g in gaps)


def breaks(rng):
    """Pareto with exponent 1.5: finite mean (3), infinite variance."""
    def spread(n):
        z = math.sqrt(n) * ((1 + rng.pareto(1.5, size=(1000, n))).mean(axis=1) - 3)
        return np.subtract(*np.percentile(z, [75, 25]))

    small, large = spread(100), spread(10000)
    assert large > 1.6 * small
    return f"infinite variance: the spread should settle, it grows from {small:.1f} to {large:.1f}"


def figure(ax, rng):
    x = np.linspace(-3.5, 4.5, 300)
    for n, color in ((1, "#b9b2a4"), (10, "#0e0e10")):
        z = (rng.gamma(n, size=60000) - n) / math.sqrt(n)
        ax.hist(z, bins=90, range=(-3.5, 4.5), density=True, histtype="step", linewidth=2, color=color, label=f"average of {n} exponential draw{'s' if n > 1 else ''}")
    ax.plot(x, np.exp(-(x**2) / 2) / math.sqrt(2 * math.pi), color="#ff6b0a", label="Gaussian")
    ax.set_xlabel("normalized average")
    ax.legend()
