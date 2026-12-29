"""log p(x) = ELBO + KL(q ‖ posterior), for every q."""
import numpy as np

TITLE = "The evidence lower bound (ELBO)"
TITLE_FR = "La borne variationnelle (ELBO)"
NEEDS = ["gibbs_inequality"]


def elbo(q, joint):
    """joint[z] = p(x, z) for the observed x."""
    return np.sum(q * (np.log(joint) - np.log(q)))


def check(rng):
    for _ in range(5000):
        joint = rng.dirichlet(np.ones(6)) * rng.uniform(0.01, 1)
        q, evidence, posterior = rng.dirichlet(np.ones(6)), joint.sum(), joint / joint.sum()
        gap = np.sum(q * np.log(q / posterior))
        assert np.isclose(np.log(evidence), elbo(q, joint) + gap) and gap >= 0
        assert np.isclose(np.log(evidence), elbo(posterior, joint))
    return "5,000 models: log p(x) = ELBO + KL, and the exact posterior closes the gap"


def breaks(rng):
    """Two linked hidden bits, but a q that treats them as independent."""
    posterior = np.array([[0.45, 0.05], [0.05, 0.45]])
    a, b = np.meshgrid(np.linspace(0.001, 0.999, 400), np.linspace(0.001, 0.999, 400))
    q = np.array([[a * b, a * (1 - b)], [(1 - a) * b, (1 - a) * (1 - b)]])
    gap = np.sum(q * np.log(q / posterior[:, :, None, None]), axis=(0, 1)).min()
    assert gap > 0.3
    return f"q too simple: the best one still leaves a gap of {gap:.2f}"


def figure(ax, rng):
    joint = np.array([0.03, 0.09])
    q = np.linspace(0.001, 0.999, 300)
    values = np.array([elbo(np.array([v, 1 - v]), joint) for v in q])
    ax.axhline(np.log(joint.sum()), color="#0e0e10", label="log p(x)")
    ax.plot(q, values, color="#ff6b0a", label="ELBO")
    ax.fill_between(q, values, np.log(joint.sum()), color="#b9b2a4", alpha=0.35, linewidth=0, label="gap = KL(q ‖ posterior)")
    ax.set_xlabel("q(z = 0)")
    ax.legend(loc="lower center")
