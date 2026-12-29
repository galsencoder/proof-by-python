"""An error bar valid for every n, with no Gaussian assumption."""
import math

import numpy as np

TITLE = "Hoeffding's inequality"
TITLE_FR = "L'inégalité de Hoeffding"
NEEDS = []


def bound(n, eps, width=1.0):
    return 2 * math.exp(-2 * n * eps**2 / width**2)


def samples_needed(eps, delta):
    """Test examples needed to know an accuracy within ± eps with probability 1 − delta."""
    return math.ceil(math.log(2 / delta) / (2 * eps**2))


def check(rng):
    for p in (0.5, 0.9, 0.99):
        for n in (20, 100, 500):
            means = rng.binomial(n, p, size=100000) / n
            for eps in (0.05, 0.1, 0.2):
                assert np.mean(np.abs(means - p) >= eps - 1e-12) <= bound(n, eps)
    return f"27 cases under the bound; ±1% at 95% needs {samples_needed(0.01, 0.05):,} examples"


def breaks(rng):
    """A lottery pays 1,000 once in 1,000. Guessing the range from the data gives false certainty."""
    tickets = 1000.0 * (rng.random((20000, 100)) < 0.001)  # true mean: 1
    certain_and_wrong = np.mean(np.ptp(tickets, axis=1) == 0)  # observed range 0, so "error 0"
    assert certain_and_wrong > 0.85
    return f"range guessed from the data: certain and wrong {certain_and_wrong:.0%} of the time"


def figure(ax, rng):
    n = np.arange(10, 1001, 10)
    miss = [np.mean(np.abs(rng.binomial(k, 0.5, size=200000) / k - 0.5) >= 0.1 - 1e-12) for k in n]
    ax.semilogy(n, [bound(k, 0.1) for k in n], color="#ff6b0a", label="Hoeffding's bound")
    ax.semilogy(n, np.where(np.array(miss) > 0, miss, np.nan), color="#0e0e10", label="measured, fair coin")
    ax.set_xlim(0, 400)
    ax.set_ylim(1e-5, 3)
    ax.set_xlabel("number of samples")
    ax.set_ylabel("chance to miss by 0.1 or more")
    ax.legend()
