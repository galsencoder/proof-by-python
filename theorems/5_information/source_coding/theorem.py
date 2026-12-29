"""Entropy is the limit of compression, and Huffman codes get within one bit."""
import heapq

import numpy as np

TITLE = "Shannon's source coding theorem"
TITLE_FR = "Le théorème de codage de Shannon"
NEEDS = ["gibbs_inequality"]


def entropy(p):
    return -np.sum(p * np.log2(p))


def huffman_lengths(p):
    """Merge the two rarest groups again and again. Each merge adds one bit to their symbols."""
    heap = [(weight, i, [i]) for i, weight in enumerate(p)]
    lengths = np.zeros(len(p), int)
    heapq.heapify(heap)
    while len(heap) > 1:
        (w1, _, a), (w2, i, b) = heapq.heappop(heap), heapq.heappop(heap)
        lengths[a + b] += 1
        heapq.heappush(heap, (w1 + w2, i, a + b))
    return lengths


def check(rng):
    waste = []
    for _ in range(2000):
        p = rng.dirichlet(np.full(rng.integers(2, 30), 0.5)) + 1e-9
        p /= p.sum()
        lengths = huffman_lengths(p)
        assert np.sum(2.0**-lengths) <= 1 + 1e-12  # Kraft
        waste.append(p @ lengths - entropy(p))
    assert min(waste) >= -1e-12 and max(waste) < 1
    return f"2,000 sources: Huffman wastes between {min(waste):.3f} and {max(waste):.3f} bit"


def breaks(rng):
    """The code a=0, b=1, c=01 is shorter than the entropy, because it cannot be decoded."""
    code, p = {"a": "0", "b": "1", "c": "01"}, np.full(3, 1 / 3)
    average = p @ [len(word) for word in code.values()]
    assert average < entropy(p) and code["a"] + code["b"] == code["c"]
    return f"without the prefix rule: {average:.2f} < {entropy(p):.2f} bits, but '01' means both 'ab' and 'c'"


def figure(ax, rng):
    p = np.linspace(0.02, 0.98, 97)
    for block, color in ((1, "#b9b2a4"), (4, "#ff6b0a")):
        cost = []
        for v in p:
            joint = np.array([1.0])
            for _ in range(block):
                joint = np.outer(joint, [v, 1 - v]).ravel()
            cost.append(joint @ huffman_lengths(joint) / block)
        ax.plot(p, cost, color=color, label=f"Huffman, blocks of {block}")
    ax.plot(p, [entropy(np.array([v, 1 - v])) for v in p], color="#0e0e10", label="entropy: the limit")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("probability of heads")
    ax.set_ylabel("bits per coin flip")
    ax.legend(loc="lower center")
