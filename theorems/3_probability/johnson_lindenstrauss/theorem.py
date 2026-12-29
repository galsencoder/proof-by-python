"""A random projection keeps every distance, in a dimension that depends only on log N."""
import math

import numpy as np

TITLE = "The Johnson–Lindenstrauss lemma"
TITLE_FR = "Le lemme de Johnson–Lindenstrauss"
NEEDS = ["hoeffding"]


def dimension_needed(points, eps):
    return math.floor(2 * math.log(points) / (eps**2 / 4 - eps**3 / 6)) + 1


def worst_distortion(before, after):
    """Largest relative error on the squared distances between all pairs."""
    pairs = np.triu_indices(len(before), 1)
    d0, d1 = (np.sum((X[pairs[0]] - X[pairs[1]]) ** 2, axis=1) for X in (before, after))
    return np.abs(d1 / d0 - 1).max()


def project(X, k, rng):
    return X @ rng.normal(size=(X.shape[1], k)) / math.sqrt(k)


def check(rng):
    X, eps = rng.normal(size=(50, 5000)) * rng.exponential(size=5000), 0.3
    k = dimension_needed(50, eps)
    worst = np.array([worst_distortion(X, project(X, k, rng)) for _ in range(20)])
    assert worst.min() <= eps  # the lemma says that a good projection exists, not that each one is good
    assert worst_distortion(X, project(X, 2 * k, rng)) <= eps  # twice the size: failure below 1 in 2,500
    return f"5,000 → {k} dimensions: {np.sum(worst <= eps)} of 20 random draws keep all 1,225 distances"


def breaks(rng):
    """Keeping k coordinates at random is not a random projection."""
    X = np.eye(5000)[:50]
    kept = X[:, rng.permutation(5000)[:dimension_needed(50, 0.3)]]
    assert worst_distortion(X, kept) == 1
    return "keeping random coordinates instead: some points become identical"


def figure(ax, rng):
    X = rng.normal(size=(40, 2000))
    ks = np.unique(np.logspace(0.7, 3.3, 22).astype(int))
    ax.loglog(ks, [np.mean([worst_distortion(X, project(X, k, rng)) for _ in range(5)]) for k in ks], "o-", color="#ff6b0a", label="random projection, 40 points in dimension 2,000")
    ax.loglog(ks, 5 / np.sqrt(ks), "--", color="#0e0e10", label="slope 1/√k")
    ax.set_xlabel("dimension k after projection")
    ax.set_ylabel("worst relative error")
    ax.legend()
