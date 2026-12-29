"""The animated picture at the top of the README. Its lines come from the real checks."""
from html import escape

import numpy as np

from engine.figures import CREAM, GREY, INK, ORANGE

SHOWN = ("svd", "gradient_descent_rate", "james_stein", "softmax_max_entropy", "permutation_equivariance")
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
SANS = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def hero(theorems):
    """Without animation support, every line is simply visible."""
    lines, y, delay = [], 236, 1.0

    def add(x, color, text, cls="line"):
        lines.append(f'<text class="{cls}" style="animation-delay:{delay:.1f}s" x="{x}" y="{y}" fill="{color}">{escape(text)}</text>')

    for t in (t for t in theorems if t.name in SHOWN):
        for word, color, function in (("holds", ORANGE, t.module.check), ("breaks", GREY, t.module.breaks)):
            message = function(np.random.default_rng(0))
            message = message if len(message) < 72 else message[:69].rsplit(" ", 1)[0].rstrip(":,") + " …"
            add(56, color, word)
            add(130, CREAM, t.title if word == "holds" else "")
            add(480, CREAM if word == "holds" else GREY, message)
            y, delay = y + 25, delay + 0.45
        y += 7
    y += 12
    add(56, CREAM, f"{len(theorems)} theorems checked. A check is evidence. The proof is on the page.")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {y + 44}" role="img" aria-label="Proof by Python: the theorems behind AI, proved, coded and checked">
<style>
.line {{ animation: show 0.01s linear both }}
@keyframes show {{ from {{ opacity: 0 }} to {{ opacity: 1 }} }}
@media (prefers-reduced-motion: reduce) {{ .line {{ animation: none }} }}
</style>
<rect width="1120" height="{y + 44}" rx="14" fill="{INK}"/>
<g font-family="{SANS}">
<text x="56" y="92" font-size="50" font-weight="800" fill="{CREAM}">Proof by <tspan fill="{ORANGE}">Python</tspan></text>
<text x="56" y="132" font-size="21" fill="{GREY}">The theorems behind AI. Proved on paper, coded from the proof, checked by machine.</text>
</g>
<g font-family="{MONO}" font-size="14.5">
<text x="56" y="194" fill="{CREAM}"><tspan fill="{ORANGE}">$</tspan> python prove.py</text>
{chr(10).join(lines)}
</g>
</svg>
"""
