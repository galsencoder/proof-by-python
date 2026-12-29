"""The KL divergence is never negative, and it is not a distance."""
import numpy as np

TITLE = "Gibbs' inequality: KL ≥ 0"
TITLE_FR = "L'inégalité de Gibbs : KL ≥ 0"
NEEDS = ["jensen"]


def kl(p, q):
    """KL(p ‖ q) in nats. Terms with p = 0 count for nothing."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    seen = p > 0
    with np.errstate(divide="ignore"):
        return np.sum(p[seen] * np.log(p[seen] / q[seen]))


def check(rng):
    pairs = rng.dirichlet(np.ones(8), size=(10000, 2))
    smallest = min(kl(p, q) for p, q in pairs)
    assert smallest > 0
    assert all(abs(kl(p, p)) < 1e-12 for p, _ in pairs[:100])
    return f"10,000 random pairs: the smallest KL is {smallest:.3f}, and KL(p ‖ p) = 0"


def breaks(rng):
    p, r, q = (0.5, 0.5), (0.25, 0.75), (0.1, 0.9)
    assert kl(p, q) > kl(p, r) + kl(r, q) and not np.isclose(kl(p, q), kl(q, p))
    return f"not a distance: straight {kl(p, q):.2f}, with a detour {kl(p, r) + kl(r, q):.2f}"


def figure(ax, rng):
    q = np.linspace(0.005, 0.995, 300)
    ax.plot(q, [kl((0.3, 0.7), (v, 1 - v)) for v in q], color="#ff6b0a", label="KL(p ‖ q)")
    ax.plot(q, [kl((v, 1 - v), (0.3, 0.7)) for v in q], color="#0e0e10", label="KL(q ‖ p)")
    ax.axvline(0.3, linestyle="--", color="#b9b2a4", label="q = p")
    ax.set_ylim(-0.05, 1.5)
    ax.set_xlabel("q, for a coin with p = 0.3")
    ax.legend(loc="upper center")
