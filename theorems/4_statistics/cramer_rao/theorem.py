"""No unbiased estimator can have a variance below 1 / (n × Fisher information)."""
import numpy as np

TITLE = "The Cramér–Rao bound"
TITLE_FR = "La borne de Cramér–Rao"
NEEDS = []


def check(rng):
    """Mean of a Gaussian with variance 1: the Fisher information is 1, so the bound is 1/n."""
    n, x = 101, rng.normal(size=(40000, 101))
    mean, median, trimmed = (n * v.var() for v in (x.mean(1), np.median(x, 1), np.sort(x, 1)[:, 10:-10].mean(1)))
    assert abs(mean - 1) < 0.03 and median > 1.4 and trimmed > 1.02
    return f"variance ÷ bound: mean {mean:.2f}, trimmed mean {trimmed:.2f}, median {median:.2f}"


def breaks(rng):
    """Uniform on [0, θ]: the support moves with θ, and the proof falls apart."""
    n, theta = 100, 1.0
    estimate = (n + 1) / n * rng.uniform(0, theta, size=(40000, n)).max(axis=1)
    false_bound = theta**2 / n
    assert abs(estimate.mean() - theta) < 1e-3 and estimate.var() < false_bound / 50
    return f"uniform on [0, θ]: unbiased, and {false_bound / estimate.var():.0f} times below the 'bound'"


def figure(ax, rng):
    ns = np.array([3, 5, 11, 21, 51, 101, 301])
    x = [rng.normal(size=(8000, n)) for n in ns]
    ax.loglog(ns, 1 / ns, color="#0e0e10", label="Cramér–Rao bound")
    ax.loglog(ns, [np.median(v, 1).var() for v in x], "o-", color="#b9b2a4", label="median")
    ax.loglog(ns, [v.mean(1).var() for v in x], "o", color="#ff6b0a", markersize=8, label="mean")
    ax.set_xlabel("sample size")
    ax.set_ylabel("variance of the estimator")
    ax.legend()
