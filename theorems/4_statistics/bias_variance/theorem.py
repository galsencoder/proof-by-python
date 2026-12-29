"""Expected error = noise + bias² + variance."""
import numpy as np

TITLE = "The bias–variance decomposition"
TITLE_FR = "La décomposition biais–variance"
NEEDS = []

NOISE = 0.3
X = np.linspace(-1, 1, 20)


def truth(x):
    return np.sin(3 * x)


def study(degree, rng, repeats=4000):
    """Fit many polynomials on fresh noise. Returns bias², variance, test error, training error."""
    fit = np.vander(X, degree + 1) @ np.linalg.pinv(np.vander(X, degree + 1))
    y = truth(X) + NOISE * rng.normal(size=(repeats, 20))
    predictions = y @ fit.T
    fresh = truth(X) + NOISE * rng.normal(size=(repeats, 20))
    bias2 = np.mean((predictions.mean(axis=0) - truth(X)) ** 2)
    return bias2, np.mean(predictions.var(axis=0)), np.mean((fresh - predictions) ** 2), np.mean((y - predictions) ** 2)


def check(rng):
    for degree in range(10):
        bias2, variance, test, _ = study(degree, rng)
        assert abs(NOISE**2 + bias2 + variance - test) < 0.01 * test + 0.002
    return f"10 models: noise + bias² + variance = test error (degree 9: {test:.3f})"


def breaks(rng):
    bias2, variance, _, train = study(9, rng)
    assert train < NOISE**2 < NOISE**2 + bias2 + variance
    return f"on the training points the error is {train:.3f}, below the noise {NOISE**2:.3f}"


def figure(ax, rng):
    degrees = np.arange(0, 13)
    bias2, variance, test, train = np.array([study(d, rng) for d in degrees]).T
    ax.semilogy(degrees, test, color="#ff6b0a", label="test error")
    ax.semilogy(degrees, bias2, color="#0e0e10", label="bias²")
    ax.semilogy(degrees, variance, color="#b9b2a4", label="variance")
    ax.axhline(NOISE**2, linestyle="--", color="#0e0e10", linewidth=1.2, label="noise")
    ax.set_ylim(1e-3, 1)
    ax.set_xlabel("degree of the polynomial")
    ax.legend(ncol=2)
