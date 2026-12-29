"""Weights of variance 2/n keep a deep ReLU network alive at the start."""
import numpy as np

TITLE = "He initialization"
TITLE_FR = "L'initialisation de He"
NEEDS = []


def energies(variance, rng, depth=20, width=256, residual=False):
    """Mean square of each layer, starting from an input of mean square 1."""
    h, out = rng.choice([-1.0, 1.0], size=width), []
    for _ in range(depth):
        step = np.sqrt(variance / width) * rng.normal(size=(width, width)) @ np.maximum(h, 0)
        h = h + step if residual else step
        out.append(np.mean(h**2))
    return np.array(out)


def check(rng):
    runs = np.mean([energies(2.0, rng) for _ in range(40)], axis=0)
    assert np.all((runs > 0.7) & (runs < 1.4))
    return f"variance 2/n: energy {runs[-1]:.2f} after 20 layers (it started at 1)"


def breaks(rng):
    small = np.mean([energies(1.0, rng)[-1] for _ in range(20)])
    residual = np.mean([energies(2.0, rng, residual=True)[-1] for _ in range(20)])
    assert small < 1e-4 and residual > 1e5
    return f"after 20 layers: {small:.0e} with variance 1/n, {residual:.0e} with residual connections"


def figure(ax, rng):
    for variance, color in ((3.0, "#0e0e10"), (2.0, "#ff6b0a"), (1.0, "#b9b2a4")):
        runs = np.mean([energies(variance, rng) for _ in range(10)], axis=0)
        ax.semilogy(np.arange(1, 21), runs, color=color, label=f"variance {variance:g}/n")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("layer")
    ax.set_ylabel("mean square of the layer")
    ax.legend()
