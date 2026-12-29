"""Multiply again and again, and only the top eigenvector survives."""
import numpy as np

TITLE = "Power iteration converges"
TITLE_FR = "La méthode de la puissance converge"
NEEDS = ["spectral_theorem"]


def tangent(x, q):
    """Tangent of the angle between x and the unit vector q."""
    along = q @ x
    return np.linalg.norm(x - along * q) / abs(along)


def check(rng):
    Q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    values = np.array([3.0, -2.4, 2.0, 1.0, -0.5, 0.1])
    A, x = Q @ np.diag(values) @ Q.T, rng.normal(size=6)
    start = tangent(x, Q[:, 0])
    for k in range(1, 61):
        x = A @ x
        x /= np.linalg.norm(x)
        assert tangent(x, Q[:, 0]) <= (2.4 / 3) ** k * start + 1e-12
    return f"angle after 60 steps: {tangent(x, Q[:, 0]):.0e}, below the bound at every step"


def breaks(rng):
    A, x = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([1.0, 0.0])  # eigenvalues 1 and -1
    for _ in range(1000):
        x = A @ x
    assert np.array_equal(x, [1, 0]) and np.array_equal(A @ x, [0, 1])
    return "eigenvalues 1 and −1: the vector flips forever"


def figure(ax, rng):
    for ratio, color in ((0.5, "#0e0e10"), (0.8, "#ff6b0a"), (0.95, "#b9b2a4")):
        A, x, angles = np.diag([1.0, ratio, ratio / 2]), np.ones(3), []
        for _ in range(41):
            angles.append(tangent(x, np.eye(3)[0]))
            x = A @ x
        ax.semilogy(angles, color=color, label=f"|λ₂| / |λ₁| = {ratio}")
    ax.set_xlabel("step")
    ax.set_ylabel("tan(angle to the top eigenvector)")
    ax.legend()
