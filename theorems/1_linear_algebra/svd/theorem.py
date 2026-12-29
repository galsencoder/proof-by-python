"""Build the singular value decomposition from the spectral theorem."""
import numpy as np

TITLE = "The singular value decomposition"
TITLE_FR = "La décomposition en valeurs singulières"
NEEDS = ["spectral_theorem"]


def svd_from_eigenvectors(A):
    """Exactly the construction of the proof, for a matrix of full column rank."""
    values, V = np.linalg.eigh(A.T @ A)
    values, V = values[::-1], V[:, ::-1]
    sigma = np.sqrt(np.maximum(values, 0))
    return A @ V / np.maximum(sigma, 1e-300), sigma, V


def check(rng):
    A = rng.normal(size=(8, 5))
    U, sigma, V = svd_from_eigenvectors(A)
    assert np.allclose(U.T @ U, np.eye(5)), "U is not orthonormal"
    error = np.abs(U @ np.diag(sigma) @ V.T - A).max()
    assert error < 1e-10
    return f"A = UΣVᵀ up to {error:.0e}"


def breaks(rng):
    """The theorem is exact, but squaring A destroys small singular values in floating point."""
    Q1, Q2 = (np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(2))
    A = Q1 @ np.diag([1.0, 1e-10]) @ Q2
    ours, library = svd_from_eigenvectors(A)[1][1], np.linalg.svd(A)[1][1]
    assert abs(library - 1e-10) < 1e-13
    assert abs(ours - 1e-10) > 0.5e-10
    return f"floating point: σ₂ = 1e-10 comes out as {ours:.1e}"


def figure(ax, rng):
    true = 10.0 ** -np.arange(0, 15)
    Q1, Q2 = (np.linalg.qr(rng.normal(size=(15, 15)))[0] for _ in range(2))
    A = Q1 @ np.diag(true) @ Q2
    ax.semilogy(true, "o", color="#b9b2a4", markersize=13, label="true singular values")
    ax.semilogy(np.linalg.svd(A)[1], "o", color="#0e0e10", markersize=6, label="numpy.linalg.svd")
    ax.semilogy(np.maximum(svd_from_eigenvectors(A)[1], 1e-16), "x", color="#ff6b0a", markersize=9, markeredgewidth=2.4, label="through AᵀA")
    ax.set_xlabel("index")
    ax.set_ylabel("singular value")
    ax.legend()
