"""Every folder in theorems/<domain>/<name>/ is one theorem."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = {
    "1_linear_algebra": ("Linear algebra", "Algèbre linéaire"),
    "2_optimization": ("Calculus and optimization", "Calcul et optimisation"),
    "3_probability": ("Probability", "Probabilités"),
    "4_statistics": ("Statistics", "Statistiques"),
    "5_information": ("Information theory", "Théorie de l'information"),
    "6_deep_learning": ("Deep learning", "Apprentissage profond"),
}


class Theorem:
    def __init__(self, folder):
        self.folder = folder
        self.name = folder.name
        self.domain = folder.parent.name
        self.path = folder.relative_to(ROOT).as_posix()
        self.source = (folder / "theorem.py").read_text(encoding="utf-8")
        spec = importlib.util.spec_from_file_location(self.name, folder / "theorem.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.title = self.module.TITLE
        self.title_fr = self.module.TITLE_FR
        self.needs = self.module.NEEDS


def library():
    """All theorems, domain by domain, each one after those its proof needs."""
    found = {f.parent.name: Theorem(f.parent) for f in sorted((ROOT / "theorems").glob("*/*/theorem.py"))}
    ordered, visiting = [], set()

    def visit(name, asked_by):
        if name not in found:
            raise SystemExit(f"{asked_by} needs '{name}', which does not exist.")
        if found[name] in ordered:
            return
        if name in visiting:
            raise SystemExit(f"Circular proof: '{name}' depends on itself.")
        visiting.add(name)
        for other in found[name].needs:
            visit(other, name)
        ordered.append(found[name])

    for name in found:
        visit(name, name)
    return sorted(ordered, key=lambda t: t.domain)
