"""Run the checks.

    python prove.py          every theorem
    python prove.py svd      one theorem, or every name containing "svd"
"""
import os
import sys
import time

import numpy as np

from engine.library import DOMAINS, library

COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def orange(text):
    return f"\033[38;5;208m{text}\033[0m" if COLOR else text


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if os.name == "nt":
        os.system("")  # turns colors on in the old Windows terminal
    wanted = sys.argv[1].lower().replace("-", "_") if len(sys.argv) > 1 else ""
    theorems = [t for t in library() if wanted in t.name]
    if not theorems:
        sys.exit(f"No theorem is called '{wanted}'.")
    failures, domain, start = 0, None, time.time()
    for t in theorems:
        if t.domain != domain:
            domain = t.domain
            print(f"\n{DOMAINS[domain][0]}")
        for word, function in (("holds", t.module.check), ("breaks", t.module.breaks)):
            try:
                message = function(np.random.default_rng(0))
                print(f"  {orange(word.ljust(7))} {t.title if word == 'holds' else '':<44} {message}")
            except AssertionError as error:
                failures += 1
                print(f"  FAILED  {t.title:<44} {word}: {error or 'an assertion is false'}")
    if failures:
        print(f"\n{failures} check(s) failed.")
        return 1
    print(f"\n{len(theorems)} theorem(s) checked in {time.time() - start:.1f} s. A check is evidence. The proof is on the page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
