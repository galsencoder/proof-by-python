"""Without positions, self-attention cannot see the order of the words."""
import numpy as np

TITLE = "Self-attention ignores word order"
TITLE_FR = "L'auto-attention ignore l'ordre des mots"
NEEDS = []


def attention(X, weights, causal=False):
    Q, K, V = (X @ W for W in weights)
    scores = Q @ K.T / np.sqrt(K.shape[1])
    if causal:
        scores = np.where(np.tri(len(X)) == 1, scores, -np.inf)
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True) @ V


def order_effect(rng, causal=False, positions=0.0, repeats=200):
    """Largest difference between 'shuffle then attend' and 'attend then shuffle'."""
    worst, P = 0, positions * rng.normal(size=(8, 16))
    for _ in range(repeats):
        X, weights, order = rng.normal(size=(8, 16)), rng.normal(size=(3, 16, 16)) / 4, rng.permutation(8)
        before = attention(X[order] + P, weights, causal)
        after = attention(X + P, weights, causal)[order]
        worst = max(worst, np.abs(before - after).max())
    return worst


def check(rng):
    worst = order_effect(rng)
    assert worst < 1e-12
    return f"200 shuffled sentences: the outputs are only shuffled, up to {worst:.0e}"


def breaks(rng):
    mask, positions = order_effect(rng, causal=True), order_effect(rng, positions=1.0)
    assert mask > 0.1 and positions > 0.1
    return f"order becomes visible with a causal mask ({mask:.1f}) or with positions ({positions:.1f})"


def figure(ax, rng):
    strength = np.linspace(0, 1, 11)
    ax.plot(strength, [order_effect(np.random.default_rng(1), positions=s, repeats=60) for s in strength], "o-", color="#ff6b0a")
    ax.set_xlabel("strength of the position vectors")
    ax.set_ylabel("largest effect of word order")
    ax.set_ylim(bottom=0)
