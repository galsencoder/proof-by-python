"""Honest prediction intervals around any model, even a bad one."""
import math

import numpy as np

TITLE = "Conformal prediction"
TITLE_FR = "La prédiction conforme"
NEEDS = []


def threshold(scores, alpha):
    """The k-th smallest calibration score, with k = ⌈(n + 1)(1 − α)⌉."""
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return np.sort(scores)[k - 1] if k <= len(scores) else np.inf


def coverage(rng, shift=0.0, n=99, alpha=0.1, repeats=20000):
    """A terrible model: it always answers 0, while y depends on x. Score = |y − prediction|."""
    draw = lambda size, s: np.exp(rng.normal(s, 1, size=size)) + rng.normal(size=size)
    calibration, test = np.abs(draw((repeats, n), 0.0)), np.abs(draw(repeats, shift))
    return np.mean([t <= threshold(c, alpha) for c, t in zip(calibration, test)])


def check(rng):
    covered = coverage(rng)
    assert 0.89 < covered < 0.91  # between 1 − α and 1 − α + 1/(n + 1), up to simulation noise
    return f"asked 90%, got {covered:.1%}, with a model that always answers 0"


def breaks(rng):
    covered = coverage(rng, shift=1.0)
    assert covered < 0.75
    return f"the world changes after calibration: coverage falls to {covered:.0%}"


def figure(ax, rng):
    shifts = np.linspace(0, 2, 11)
    ax.plot(shifts, [coverage(rng, s, repeats=3000) for s in shifts], "o-", color="#ff6b0a", label="actual coverage")
    ax.axhline(0.9, linestyle="--", color="#0e0e10", label="promised coverage")
    ax.set_ylim(0, 1)
    ax.set_xlabel("how much the data changed since calibration")
    ax.set_ylabel("coverage")
    ax.legend(loc="lower left")
