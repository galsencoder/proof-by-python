"""Among linear unbiased estimators, ordinary least squares has the smallest variance."""
import numpy as np

TITLE = "The Gauss–Markov theorem"
TITLE_FR = "Le théorème de Gauss–Markov"
NEEDS = ["least_squares"]


def ols(X):
    """The matrix C such that the estimate is C @ y."""
    return np.linalg.pinv(X)


def check(rng):
    X, smallest = rng.normal(size=(30, 4)), np.inf
    residual_maker = np.eye(30) - X @ ols(X)
    for _ in range(500):  # every linear unbiased rival is OLS + D with DX = 0
        C = ols(X) + rng.normal(size=(4, 30)) @ residual_maker
        assert np.allclose(C @ X, np.eye(4))
        extra = C @ C.T - ols(X) @ ols(X).T
        smallest = min(smallest, np.linalg.eigvalsh(extra)[0])
    assert smallest > 0
    return "500 unbiased rivals: more variance in every direction"


def breaks(rng):
    """Noise with unequal variances: weighting the data beats ordinary least squares."""
    X, variances = rng.normal(size=(100, 2)), np.logspace(-2, 2, 100)
    W = X.T / variances
    weighted = np.linalg.solve(W @ X, W)
    risk = [np.trace(C * variances @ C.T) for C in (ols(X), weighted)]
    assert np.allclose(weighted @ X, np.eye(2)) and risk[0] > 10 * risk[1]
    return f"unequal noise: weighted least squares has {risk[0] / risk[1]:.0f} times less variance"


def figure(ax, rng):
    x = np.linspace(0, 1, 12)
    X, y = np.column_stack([np.ones(12), x]), 1 + 2 * x + 0.3 * rng.normal(size=(20000, 12))
    first_last = (y[:, -1] - y[:, 0]) / (x[-1] - x[0])  # unbiased too, but wasteful
    for slopes, color, label in ((first_last, "#b9b2a4", "slope from the first and last points"), (y @ ols(X)[1], "#ff6b0a", "least squares slope")):
        ax.hist(slopes, bins=70, range=(0, 4), density=True, histtype="step", linewidth=2.4, color=color, label=label)
    ax.axvline(2, linestyle="--", color="#0e0e10", linewidth=1.2, label="true slope")
    ax.set_xlabel("estimated slope")
    ax.legend(loc="upper left", fontsize=10)
