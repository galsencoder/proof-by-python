"""The best low-rank approximation is the truncated SVD."""
import numpy as np

TITLE = "The Eckart–Young theorem"
TITLE_FR = "Le théorème d'Eckart–Young"
NEEDS = ["svd"]


def truncate(A, k):
    U, sigma, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] * sigma[:k] @ Vt[:k]


def spectral_norm(A):
    return np.linalg.svd(A, compute_uv=False)[0]


def check(rng):
    A = rng.normal(size=(12, 9))
    sigma, k = np.linalg.svd(A, compute_uv=False), 3
    best = spectral_norm(A - truncate(A, k))
    assert np.isclose(best, sigma[k])
    for _ in range(500):  # rivals: random rank-3 matrices, and small nudges of the winner
        far = rng.normal(size=(12, k)) @ rng.normal(size=(k, 9))
        near = truncate(truncate(A, k) + 0.05 * rng.normal(size=A.shape), k)
        assert min(spectral_norm(A - far), spectral_norm(A - near)) >= sigma[k] - 1e-12
    return f"error = σ₄ = {best:.3f}, and 1,000 rivals do no better"


def breaks(rng):
    """With missing entries filled by zeros, the truncated SVD is no longer the best fit."""
    seen = rng.random((30, 30)) < 0.5
    truth = np.ones((30, 30))  # rank 1, and it fits every seen entry exactly
    guess = truncate(truth * seen, 1)
    error = np.sqrt(np.mean((guess - truth)[seen] ** 2))
    assert error > 0.3
    return f"missing data: a perfect rank-1 fit exists, the SVD misses by {error:.2f}"


def figure(ax, rng):
    x = np.linspace(-1, 1, 60)
    A = np.exp(-3 * (x[:, None] - x[None]) ** 2) + 0.02 * rng.normal(size=(60, 60))
    sigma = np.linalg.svd(A, compute_uv=False)
    ranks = np.arange(1, 11)
    rivals = [[spectral_norm(A - (Q := np.linalg.qr(A @ rng.normal(size=(60, k)))[0]) @ Q.T @ A) for _ in range(12)] for k in ranks]
    for k, errors in zip(ranks, rivals):
        ax.semilogy([k] * 12, errors, "o", color="#b9b2a4", markersize=5, label="other approximations of rank k" if k == 1 else None)
    ax.semilogy(ranks, sigma[ranks], "o-", color="#ff6b0a", label="truncated SVD")
    ax.set_xlabel("rank k")
    ax.set_ylabel("spectral error")
    ax.legend()
