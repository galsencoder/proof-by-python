"""One look for every figure."""
INK, ORANGE, CREAM, GREY = "#0e0e10", "#ff6b0a", "#fbf6ec", "#b9b2a4"


def draw(theorem):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    style = {
        "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 12, "axes.linewidth": 1.2,
        "lines.linewidth": 2.4, "legend.frameon": False, "svg.hashsalt": "proof-by-python",
    }
    with plt.rc_context(style):
        figure, axes = plt.subplots(figsize=(8, 4.2))
        theorem.module.figure(axes, np.random.default_rng(0))
        figure.tight_layout()
        figure.savefig(theorem.folder / "figure.svg", metadata={"Date": None})
        plt.close(figure)
