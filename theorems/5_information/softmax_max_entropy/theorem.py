"""Softmax is the best trade-off between a high score and staying uncertain."""
import numpy as np

TITLE = "Softmax maximizes score plus entropy"
TITLE_FR = "Softmax maximise le score plus l'entropie"
NEEDS = ["gibbs_inequality"]


def softmax(scores, temperature):
    z = np.exp((scores - scores.max()) / temperature)
    return z / z.sum()


def objective(p, scores, temperature):
    """Average score + temperature × entropy."""
    return p @ scores - temperature * np.sum(p * np.log(np.maximum(p, 1e-300)), axis=-1)


def check(rng):
    for temperature in (0.2, 1.0, 5.0):
        for _ in range(100):
            scores = rng.normal(size=7)
            best = objective(softmax(scores, temperature), scores, temperature)
            assert np.isclose(best, temperature * np.log(np.sum(np.exp(scores / temperature))))
            assert np.all(objective(rng.dirichlet(np.ones(7), size=1000), scores, temperature) <= best)
    return "300 score vectors × 1,000 rivals: softmax is never beaten"


def breaks(rng):
    """At temperature 0 with a tie, the best distribution is no longer unique."""
    scores = np.array([2.0, 2.0, 0.0])
    first, second = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    assert objective(first, scores, 0) == objective(second, scores, 0) == 2
    nearly = [softmax(scores + [e, 0, 0], 1e-3)[0] for e in (-0.01, 0.01)]
    return f"near temperature 0: moving one score by 0.02 moves its probability from {nearly[0]:.0%} to {nearly[1]:.0%}"


def figure(ax, rng):
    scores, x = np.array([3.0, 2.2, 1.0, 0.4, -0.5]), np.arange(5)
    for i, (temperature, color) in enumerate(((0.3, "#ff6b0a"), (1.0, "#0e0e10"), (5.0, "#b9b2a4"))):
        ax.bar(x + 0.27 * (i - 1), softmax(scores, temperature), width=0.24, color=color, label=f"temperature {temperature:g}")
    ax.set_xticks(x, [f"{s:g}" for s in scores])
    ax.set_xlabel("score of each choice")
    ax.set_ylabel("probability")
    ax.legend()
