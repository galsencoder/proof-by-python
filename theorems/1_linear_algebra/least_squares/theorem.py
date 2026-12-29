"""The least squares solution is an orthogonal projection."""
import numpy as np

TITLE = "Least squares is a projection"
TITLE_FR = "Les moindres carrés sont une projection"
NEEDS = []


def solve(A, b):
    """The normal equations. Fine for a demonstration; prefer QR or SVD in production."""
    return np.linalg.solve(A.T @ A, A.T @ b)


def check(rng):
    A, b = rng.normal(size=(50, 4)), rng.normal(size=50)
    x = solve(A, b)
    residual = b - A @ x
    assert np.abs(A.T @ residual).max() < 1e-12, "the residual is not orthogonal to the columns"
    for _ in range(1000):
        y = x + rng.normal(size=4) * 10 ** rng.uniform(-4, 1)
        distance = residual @ residual + np.sum((A @ (x - y)) ** 2)
        assert np.isclose(np.sum((b - A @ y) ** 2), distance)  # Pythagoras
    return "residual ⟂ columns, and Pythagoras holds for 1,000 rivals"


def breaks(rng):
    a = rng.normal(size=20)
    A, b = np.column_stack([a, 2 * a]), rng.normal(size=20)
    x, y = np.linalg.pinv(A) @ b, np.linalg.pinv(A) @ b + np.array([200.0, -100.0])
    assert np.isclose(np.sum((b - A @ x) ** 2), np.sum((b - A @ y) ** 2))
    return "dependent columns: weights 200 apart give the same error"


def figure(ax, rng):
    a, b = np.array([3.0, 1.0]), np.array([1.6, 2.6])
    p = a * (a @ b) / (a @ a)
    ax.plot([-0.6, 4.2], [-0.2, 1.4], color="#b9b2a4", label="all possible predictions Ax")
    ax.annotate("", xy=b, xytext=(0, 0), arrowprops={"color": "#0e0e10", "width": 2, "headwidth": 9})
    ax.annotate("", xy=p, xytext=(0, 0), arrowprops={"color": "#ff6b0a", "width": 2, "headwidth": 9})
    ax.plot(*zip(b, p), "--", color="#0e0e10", label="residual")
    ax.text(*(b + [0.08, 0]), "b, the data")
    ax.text(*(p + [0.1, -0.28]), "best prediction", color="#ff6b0a")
    ax.set_aspect("equal")
    ax.set_xlim(-0.8, 6.4)
    ax.legend(loc="upper right")
