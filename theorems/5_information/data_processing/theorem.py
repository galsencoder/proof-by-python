"""No computation on Y can create information about X."""
import numpy as np

TITLE = "The data processing inequality"
TITLE_FR = "L'inégalité de traitement des données"
NEEDS = ["gibbs_inequality"]


def mutual_information(joint):
    """I(X; Y) in bits, from the table joint[x, y]."""
    independent = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    seen = joint > 0
    return np.sum(joint[seen] * np.log2(joint[seen] / independent[seen]))


def check(rng):
    lost = []
    for _ in range(5000):
        joint = rng.dirichlet(np.full(20, 0.3)).reshape(4, 5)  # X and Y
        channel = rng.dirichlet(np.full(6, 0.3), size=5)  # Z given Y
        lost.append(mutual_information(joint) - mutual_information(joint @ channel))
    assert min(lost) >= -1e-12
    return f"5,000 chains X → Y → Z: never a gain, {np.mean(lost):.2f} bit lost on average"


def breaks(rng):
    """The theorem holds, the intuition breaks: processing can make information usable."""
    x = rng.choice([-1.0, 1.0], size=(4000, 2))
    label = x[:, 0] * x[:, 1]  # XOR

    def explained(features):
        """Share of the label's variance explained by the best linear model."""
        A = np.column_stack([features, np.ones(len(features))])
        return 1 - np.var(label - A @ np.linalg.lstsq(A, label, rcond=None)[0]) / np.var(label)

    raw, processed = explained(x), explained(x[:, :1] * x[:, 1:])
    assert raw < 0.01 and processed > 0.999
    return f"information is not usefulness: a linear model explains {raw:.0%}, then {processed:.0%} after one product"


def figure(ax, rng):
    for noise, color in ((0.02, "#0e0e10"), (0.05, "#ff6b0a"), (0.15, "#b9b2a4")):
        flip = np.array([[1 - noise, noise], [noise, 1 - noise]])
        joint, bits = np.eye(2) / 2, []
        for _ in range(21):
            bits.append(mutual_information(joint))
            joint = joint @ flip
        ax.plot(bits, "o-", markersize=4, color=color, label=f"{noise:.0%} errors per step")
    ax.set_xlabel("number of noisy steps")
    ax.set_ylabel("bits left about the original")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend()
