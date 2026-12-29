"""Why attention divides by the square root of the dimension."""
import numpy as np

TITLE = "Why attention divides by √d"
TITLE_FR = "Pourquoi l'attention divise par √d"
NEEDS = []


def softmax(z):
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def attention(d, scale, rng, keys=16, repeats=500):
    """Average weight of the strongest key, for random queries and keys."""
    scores = np.einsum("rkd,rd->rk", rng.normal(size=(repeats, keys, d)), rng.normal(size=(repeats, d)))
    return softmax(scores / scale).max(axis=1).mean()


def check(rng):
    for d in (4, 64, 1024):
        products = np.sum(rng.choice([-1.0, 1.0], size=(10000, d)) * rng.normal(size=(10000, d)), axis=1)
        assert abs(products.var() / d - 1) < 0.06
    raw, scaled = attention(1024, 1, rng), attention(1024, 32, rng)
    assert raw > 0.9 and scaled < 0.35
    return f"variance = d; strongest of 16 weights at d = 1,024: {raw:.0%} raw, {scaled:.0%} divided by √d"


def breaks(rng):
    """If the key is correlated with the query, the scores grow like d, and √d is not enough."""
    q = rng.normal(size=(500, 1024))
    scores = np.einsum("rkd,rd->rk", rng.normal(size=(500, 16, 1024)), q)
    scores[:, 0] = np.sum(q * (0.5 * q + np.sqrt(0.75) * rng.normal(size=q.shape)), axis=1)
    weight = softmax(scores / 32)[:, 0].mean()
    assert weight > 0.99
    return f"a key correlated at 0.5 with the query still takes {weight:.1%} of the weight"


def figure(ax, rng):
    ds = 2 ** np.arange(1, 11)
    ax.semilogx(ds, [attention(d, 1, rng) for d in ds], "o-", color="#b9b2a4", label="raw scores")
    ax.semilogx(ds, [attention(d, np.sqrt(d), rng) for d in ds], "o-", color="#ff6b0a", label="divided by √d")
    ax.axhline(1 / 16, linestyle="--", color="#0e0e10", linewidth=1.2, label="equal weights, 1/16")
    ax.set_ylim(0, 1)
    ax.set_xlabel("dimension d")
    ax.set_ylabel("weight of the strongest of 16 keys")
    ax.legend(loc="center right")
