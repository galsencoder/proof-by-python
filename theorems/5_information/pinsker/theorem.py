"""A small KL divergence forces two distributions to agree on every event."""
import numpy as np

TITLE = "Pinsker's inequality"
TITLE_FR = "L'inégalité de Pinsker"
NEEDS = ["gibbs_inequality"]


def kl(p, q):
    seen = p > 0
    return np.sum(p[seen] * np.log(p[seen] / q[seen]))


def total_variation(p, q):
    """The largest disagreement between p and q about the probability of any event."""
    return 0.5 * np.abs(p - q).sum()


def check(rng):
    tightest = 0
    for _ in range(10000):
        p, q = rng.dirichlet(np.full(6, rng.uniform(0.3, 3)), size=2)
        ratio = total_variation(p, q) / np.sqrt(kl(p, q) / 2)
        assert ratio <= 1
        tightest = max(tightest, ratio)
    p, q = np.array([0.5, 0.5]), np.array([0.501, 0.499])
    near = total_variation(p, q) / np.sqrt(kl(p, q) / 2)
    assert near > 0.9999
    return f"10,000 random pairs reach {tightest:.0%} of the bound, a nearly fair coin {near:.2%}"


def breaks(rng):
    """The converse is false: distributions that almost agree can have a huge KL."""
    p, q = np.array([0.99, 0.01]), np.array([1 - 1e-300, 1e-300])
    assert total_variation(p, q) < 0.011 and kl(p, q) > 6
    return f"no converse: they differ by {total_variation(p, q):.0%} at most, yet KL = {kl(p, q):.1f}"


def figure(ax, rng):
    pairs = [rng.dirichlet(np.full(3, a), size=2) for a in rng.uniform(0.4, 4, size=1500)]
    ax.plot([kl(p, q) for p, q in pairs], [total_variation(p, q) for p, q in pairs], "o", color="#b9b2a4", markersize=3, label="random pairs")
    x = np.linspace(0, 3, 300)
    ax.plot(x, np.sqrt(x / 2), color="#ff6b0a", label="Pinsker's bound")
    ax.axhline(1, linestyle="--", color="#0e0e10", linewidth=1.2, label="largest possible value")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.3)
    ax.set_xlabel("KL(p ‖ q)")
    ax.set_ylabel("total variation")
    ax.legend(loc="lower right")
