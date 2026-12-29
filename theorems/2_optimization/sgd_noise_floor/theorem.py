"""With a constant step, SGD gets close to the minimum, then hovers at a noise floor."""
import numpy as np

TITLE = "SGD stops at a noise floor"
TITLE_FR = "La SGD s'arrête à un plancher de bruit"
NEEDS = ["gradient_descent_rate"]

CURVATURES = np.array([1.0, 2.0, 5.0, 10.0])  # so μ = 1 and L = 10


def distances(step, noise, runs, steps, rng, bias=0.0):
    """Average squared distance to the minimum, over many independent runs."""
    x, out = np.full((runs, 4), 3.0), []
    for _ in range(steps):
        gradient = CURVATURES * x + bias + noise / 2 * rng.normal(size=x.shape)  # E‖noise‖² = noise²
        x = x - step * gradient
        out.append(np.mean(np.sum(x**2, axis=1)))
    return np.array(out)


def bound(step, noise, steps):
    return (1 - step) ** np.arange(1, steps + 1) * 36 + step * noise**2


def check(rng):
    for step in (0.1, 0.03, 0.01):
        measured = distances(step, 2.0, 2000, 500, rng)
        assert np.all(measured <= 1.05 * bound(step, 2.0, 500))
    return f"3 step sizes under the bound; at step 0.01 the floor is {measured[-50:].mean():.3f}"


def breaks(rng):
    measured = distances(0.01, 2.0, 2000, 2000, rng, bias=1.0)[-1]
    limit = bound(0.01, 2.0, 2000)[-1]
    assert measured > 10 * limit
    return f"biased gradients: stuck at {measured:.2f}, far above the bound {limit:.2f}"


def figure(ax, rng):
    for step, color in ((0.1, "#0e0e10"), (0.03, "#ff6b0a"), (0.01, "#b9b2a4")):
        ax.semilogy(distances(step, 2.0, 200, 500, rng), color=color, label=f"step {step}")
    ax.set_xlabel("update")
    ax.set_ylabel("mean squared distance to the minimum")
    ax.legend()
