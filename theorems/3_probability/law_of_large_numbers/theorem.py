"""Averages settle down, as long as the variance is finite."""
import numpy as np

TITLE = "The law of large numbers"
TITLE_FR = "La loi des grands nombres"
NEEDS = []


def miss_rate(draw, mean, n, eps, repeats=4000):
    """How often the average of n draws is at least eps away from the mean."""
    return np.mean(np.abs(draw(size=(repeats, n)).mean(axis=1) - mean) >= eps)


def check(rng):
    eps, rates = 0.2, []
    for n in (25, 100, 400, 1600):
        rate = miss_rate(rng.exponential, 1.0, n, eps)  # mean 1, variance 1
        assert rate <= 1 / (n * eps**2)
        rates.append(rate)
    assert rates[-1] == 0
    return "chance to miss by 0.2: " + " → ".join(f"{r:.1%}" for r in rates)


def breaks(rng):
    few = miss_rate(rng.standard_cauchy, 0.0, 10, 1.0)
    many = miss_rate(rng.standard_cauchy, 0.0, 2000, 1.0)
    assert abs(few - 0.5) < 0.05 and abs(many - 0.5) < 0.05
    return f"Cauchy: misses {few:.0%} of the time with 10 draws, {many:.0%} with 2,000"


def figure(ax, rng):
    n = np.arange(1, 5001)
    for i in range(3):
        ax.semilogx(n, np.cumsum(rng.exponential(size=5000) - 1) / n, color="#0e0e10", linewidth=1.6, label="finite variance" if i == 0 else None)
        ax.semilogx(n, np.cumsum(rng.standard_cauchy(5000)) / n, color="#ff6b0a", linewidth=1.6, label="Cauchy" if i == 0 else None)
    ax.set_ylim(-4, 4)
    ax.set_xlabel("number of draws")
    ax.set_ylabel("running average")
    ax.legend()
