"""On a quadratic, gradient descent converges exactly when the step is below 2 / λmax."""
import numpy as np

TITLE = "The step size limit, 2 / λmax"
TITLE_FR = "La limite du pas, 2 / λmax"
NEEDS = ["spectral_theorem"]


def run(A, x, step, steps=3000):
    for _ in range(steps):
        x = x - step * A @ x
        if np.linalg.norm(x) > 1e12:
            break
    return np.linalg.norm(x)


def check(rng):
    for _ in range(20):
        B = rng.normal(size=(8, 5))
        A, x = B.T @ B, rng.normal(size=5)
        limit = 2 / np.linalg.eigvalsh(A)[-1]
        assert run(A, x, 0.98 * limit) < 1e-6
        assert run(A, x, 1.02 * limit) > 1e6
    return "20 problems: 2% below the limit converges, 2% above explodes"


def breaks(rng):
    """f(x) = log cosh x has curvature 1 at its minimum, so the 'limit' is 2. Take 2.5."""
    x, path = 0.1, []
    for _ in range(1000):
        x = x - 2.5 * np.tanh(x)
        path.append(x)
    assert 0.5 < min(np.abs(path[-100:])) and max(np.abs(path)) < 3
    return f"not quadratic: step 2.5 > 2 never explodes, it bounces at ±{abs(x):.2f}"


def figure(ax, rng):
    A = np.diag([1.0, 0.1])
    for step, color in ((1.9, "#0e0e10"), (2.0, "#b9b2a4"), (2.05, "#ff6b0a")):
        x, sizes = np.array([1.0, 1.0]), []
        for _ in range(60):
            sizes.append(np.linalg.norm(x))
            x = x - step * A @ x
        ax.semilogy(sizes, color=color, label=f"step = {step} / λmax")
    ax.set_xlabel("step number")
    ax.set_ylabel("distance to the minimum")
    ax.legend()
