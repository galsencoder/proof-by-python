"""Jump to any noise level of a diffusion model in a single step."""
import numpy as np

TITLE = "Diffusion: jump to any noise level"
TITLE_FR = "Diffusion : sauter à tout niveau de bruit"
NEEDS = []


def schedule(steps=1000):
    """The linear schedule of the original DDPM paper. Returns β and ᾱ."""
    beta = np.linspace(1e-4, 0.02, steps)
    return beta, np.cumprod(1 - beta)


def check(rng):
    beta, alpha_bar = schedule()
    x0 = 1.7
    x = np.full(50000, x0)
    for t in range(1000):
        x = np.sqrt(1 - beta[t]) * x + np.sqrt(beta[t]) * rng.normal(size=x.shape)
        if t + 1 in (100, 300, 1000):
            assert abs(x.mean() - np.sqrt(alpha_bar[t]) * x0) < 0.02
            assert abs(x.var() - (1 - alpha_bar[t])) < 0.03
    return f"1,000 small steps = 1 jump; share of the image left at the end: {np.sqrt(alpha_bar[-1]):.4f}"


def breaks(rng):
    """Keep the same β but stop too early: the end is not pure noise, and sampling starts wrong."""
    left = np.sqrt(np.cumprod(1 - np.linspace(1e-4, 0.02, 100))[-1])
    assert left > 0.5
    return f"100 steps instead of 1,000: {left:.0%} of the image is still there"


def figure(ax, rng):
    alpha_bar = schedule()[1]
    ax.plot(np.sqrt(alpha_bar), color="#ff6b0a", label="image: √ᾱ")
    ax.plot(np.sqrt(1 - alpha_bar), color="#0e0e10", label="noise: √(1 − ᾱ)")
    ax.set_xlabel("step t")
    ax.set_ylabel("weight in the mix")
    ax.legend(loc="center right")
