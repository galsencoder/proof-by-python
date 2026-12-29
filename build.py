"""Fill in the generated parts of the pages, and draw the figures.

    python build.py           everything
    python build.py svd       only the figures whose name contains "svd", then all the pages
    python build.py --check   change nothing, and fail if a page is not up to date (used by GitHub)
"""
import re
import sys

from engine.figures import draw
from engine.hero import hero
from engine.library import DOMAINS, ROOT, library

SECTIONS = (
    ("## Statement", "## Proof", "## Code", "## Where it breaks", "## Where AI uses it"),
    ("## Énoncé", "## Démonstration", "## Code", "## Où ça casse", "## Où l'IA s'en sert"),
)


def page(theorem, fr):
    return theorem.folder / ("README.fr.md" if fr else "README.md")


def fill(text, name, content, where):
    """Replace what is between <!-- name --> and <!-- /name -->."""
    pattern = re.compile(rf"(<!-- {name} -->).*?(<!-- /{name} -->)", re.S)
    if len(pattern.findall(text)) != 1:
        raise SystemExit(f"{where} must contain <!-- {name} --><!-- /{name} --> exactly once.")
    return pattern.sub(lambda m: f"{m[1]}\n{content}\n{m[2]}", text)


def anchor(title):
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def code(theorem):
    """theorem.py without its docstring, its titles and its drawing."""
    source = re.sub(r'\A""".*?"""\n', "", theorem.source, flags=re.S)
    source = re.sub(r"^(TITLE|TITLE_FR|NEEDS) = .*\n", "", source, flags=re.M)
    source = re.sub(r"^def figure\(.*?(?=^\S|\Z)", "", source, flags=re.S | re.M)
    return re.sub(r"\n{4,}", "\n\n\n", source).strip()


def hook(theorem, fr):
    """The bold sentence under the title."""
    return re.search(r"^\*\*(.+)\*\*$", page(theorem, fr).read_text(encoding="utf-8"), re.M)[1]


def theorem_page(theorem, theorems, fr):
    path = page(theorem, fr)
    where = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8")
    missing = [s for s in SECTIONS[fr] if f"\n{s}\n" not in text]
    if missing:
        raise SystemExit(f"{where} has no section: {', '.join(missing)}")
    file = "README.fr.md" if fr else "README.md"
    home, domain = f"../../../{file}", DOMAINS[theorem.domain][fr]
    link = lambda t: f"[{t.title_fr if fr else t.title}](../../{t.domain}/{t.name}/{file})"
    other = "[English](README.md)" if fr else "[Français](README.fr.md)"
    every = "Tous les théorèmes" if fr else "All theorems"
    text = fill(text, "top", f"[{domain}]({home}#{anchor(domain)}) · [{every}]({home}) · {other}", where)
    text = fill(text, "code", f"```python\n{code(theorem)}\n```", where)
    i, lines = theorems.index(theorem), []
    needs = [link(t) for t in theorems if t.name in theorem.needs]
    leads = [link(t) for t in theorems if theorem.name in t.needs]
    if needs:
        lines.append(("**La preuve utilise :** " if fr else "**The proof uses:** ") + ", ".join(needs))
    if leads:
        lines.append(("**Utilisé par :** " if fr else "**Used by:** ") + ", ".join(leads))
    run = "Vérifiez vous-même :" if fr else "Check it yourself:"
    lines.append(f"**{run}** `python prove.py {theorem.name}` · [theorem.py](theorem.py)")
    after = theorems[(i + 1) % len(theorems)]
    lines.append(("**Théorème suivant :** " if fr else "**Next theorem:** ") + link(after))
    return path, fill(text, "bottom", "---\n\n" + "\n\n".join(lines), where)


def home_page(theorems, fr):
    file = "README.fr.md" if fr else "README.md"
    text = (ROOT / file).read_text(encoding="utf-8")
    title = lambda t: t.title_fr if fr else t.title
    index = []
    for domain, names in DOMAINS.items():
        index += [f"### {names[fr]}", "", "| Théorème | En une phrase |" if fr else "| Theorem | In one sentence |", "| --- | --- |"]
        index += [f"| [{title(t)}]({t.path}/{file}) | {hook(t, fr)} |" for t in theorems if t.domain == domain]
        index.append("")
    linked = {n for t in theorems for n in t.needs} | {t.name for t in theorems if t.needs}
    graph = ["```mermaid", "graph LR"]
    graph += [f'  {t.name}["{title(t)}"]' for t in theorems if t.name in linked]
    graph += [f"  {need} --> {t.name}" for t in theorems for need in t.needs]
    graph += ["  classDef default fill:#fbf6ec,stroke:#0e0e10,color:#0e0e10", "  classDef root fill:#ff6b0a,stroke:#0e0e10,color:#0e0e10"]
    graph += [f"  class {','.join(t.name for t in theorems if t.name in linked and not t.needs)} root", "```"]
    count = f"**{len(theorems)} théorèmes, {2 * len(theorems)} vérifications.**" if fr else f"**{len(theorems)} theorems, {2 * len(theorems)} checks.**"
    for name, content in (("count", count), ("index", "\n".join(index).strip()), ("map", "\n".join(graph))):
        text = fill(text, name, content, file)
    return ROOT / file, text


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    only_check, wanted = "--check" in sys.argv, [a for a in sys.argv[1:] if not a.startswith("-")]
    theorems = library()
    pages = [theorem_page(t, theorems, fr) for t in theorems for fr in (0, 1)] + [home_page(theorems, fr) for fr in (0, 1)]
    stale = [(path, text) for path, text in pages if path.read_text(encoding="utf-8") != text]
    if only_check:
        lost = [t.path for t in theorems if not (t.folder / "figure.svg").exists()]
        for name in [path.relative_to(ROOT).as_posix() for path, _ in stale] + lost:
            print(f"not up to date: {name}")
        print("Run: python build.py" if stale or lost else "Every page is up to date.")
        return 1 if stale or lost else 0
    for path, text in stale:
        path.write_text(text, encoding="utf-8", newline="\n")
    drawn = [t for t in theorems if not wanted or any(w.replace("-", "_") in t.name for w in wanted)]
    for t in drawn:
        draw(t)
    if not wanted:
        (ROOT / ".github/images/hero.svg").write_text(hero(theorems), encoding="utf-8", newline="\n")
    print(f"{len(stale)} page(s) updated, {len(drawn)} figure(s) drawn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
