"""Diagonalize a symmetric matrix with rotations only."""
import numpy as np

TITLE = "The spectral theorem"
TITLE_FR = "Le théorème spectral"
NEEDS = []


def diagonalize(A, sweeps=12):
    """Jacobi's method: rotate two axes at a time until nothing is left off the diagonal."""
    D, Q = A.copy(), np.eye(len(A))
    for _ in range(sweeps):
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                angle = 0.5 * np.arctan2(2 * D[i, j], D[j, j] - D[i, i])
                R = np.eye(len(A))
                R[[i, j], [i, j]] = np.cos(angle)
                R[i, j], R[j, i] = np.sin(angle), -np.sin(angle)
                D, Q = R.T @ D @ R, Q @ R
    return np.diag(D), Q


def check(rng):
    A = rng.normal(size=(6, 6))
    A = A + A.T
    values, Q = diagonalize(A)
    assert np.allclose(Q.T @ Q, np.eye(6)), "Q is not orthogonal"
    error = np.abs(Q @ np.diag(values) @ Q.T - A).max()
    assert error < 1e-10
    return f"A = QΛQᵀ up to {error:.0e}"


def breaks(rng):
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    v = rng.normal(size=(2, 1000))
    cosine = (v * (turn @ v)).sum(0) / (v**2).sum(0)
    assert np.abs(cosine).max() < 1e-12
    return "not symmetric: a quarter turn moves every direction"


def figure(ax, rng):
    A = np.array([[2.0, 0.8], [0.8, 1.0]])
    t = np.linspace(0, 2 * np.pi, 200)
    circle = np.array([np.cos(t), np.sin(t)])
    ax.plot(*circle, color="#b9b2a4", label="unit circle")
    ax.plot(*(A @ circle), color="#0e0e10", label="its image under A")
    values, Q = diagonalize(A)
    for value, q in zip(values, Q.T):
        ax.annotate("", xy=value * q, xytext=(0, 0), arrowprops={"color": "#ff6b0a", "width": 2, "headwidth": 9})
    ax.plot([], [], color="#ff6b0a", label="eigenvectors: only stretched")
    ax.set_aspect("equal")
    ax.set_xlim(-2.4, 6.2)
    ax.legend(loc="center right")
