#!/usr/bin/env python3
"""Deliver the generated tables and figures from outputs/ into the paper repository.

The journal wants a self-contained manuscript source, so the tables are inlined in
paper.tex and supplementary.tex rather than kept as separate files. Every generated
table is a single table environment with a unique \\label: the sync finds the
environment carrying that label in whichever source holds it and replaces it with the
generated text. A table can therefore move within or between the two sources without
any change here. Figures are delivered as files, one per figure, as the journal asks.

Edit the analysis and re-run the sync, never the delivered copy: an edit made in the
manuscript is overwritten, and until then `--check` reports the table as differing.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

from adaptive_behaviour import paths

BEGIN, END = r"\begin{table}", r"\end{table}"
LABEL = re.compile(r"\\label\{([^}]+)\}")


def _label(text: str, source: Path) -> str:
    """The one label of a generated table."""
    labels = LABEL.findall(text)
    if len(labels) != 1:
        raise SystemExit(f"{paths.rel(source)}: expected one \\label, found {len(labels)}")
    return labels[0]


def _span(doc: str, label: str, where: Path) -> tuple[int, int]:
    """Extent of the table environment that carries \\label{label} in a source."""
    at = doc.find(rf"\label{{{label}}}")
    start, end = doc.rfind(BEGIN, 0, at), doc.find(END, at)
    if start < 0 or end < 0 or doc.rfind(END, 0, at) > start:
        raise SystemExit(f"{paths.rel(where)}: \\label{{{label}}} is not inside a table")
    return start, end + len(END)


def _tables(docs: dict[Path, str]) -> list[tuple[Path, str, Path | None, tuple | None, str]]:
    """(generated file, label, source holding it, its span there, generated text)."""
    out = []
    for gen in sorted(paths.OUTPUTS_TABLES.glob("*.tex")):
        text = gen.read_text().strip()
        label = _label(text, gen)
        holders = [p for p, d in docs.items() if rf"\label{{{label}}}" in d]
        if len(holders) > 1 or any(d.count(rf"\label{{{label}}}") > 1 for d in docs.values()):
            raise SystemExit(f"\\label{{{label}}} is defined more than once in the manuscript")
        where = holders[0] if holders else None
        span = _span(docs[where], label, where) if where else None
        out.append((gen, label, where, span, text))
    return out


def _figures() -> list[tuple[Path, Path]]:
    """(source, destination) for the upload files, Figure1.pdf to Figure4.pdf."""
    names = [f"Figure{n}.pdf" for n in range(1, 5)]
    return [(paths.OUTPUTS_FIGURES / n, paths.PAPER_FIGURES / n)
            for n in names if (paths.OUTPUTS_FIGURES / n).exists()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="compare without writing; exit 1 if anything differs")
    args = ap.parse_args()

    docs = {p: p.read_text() for p in paths.PAPER_SOURCES}
    tables = _tables(docs)
    figures = _figures()
    if not tables:
        print(f"nothing to sync: {paths.rel(paths.OUTPUTS_TABLES)} is empty", file=sys.stderr)
        return 1

    missing = [(g, lab) for g, lab, where, _, _ in tables if where is None]
    stale = [t for t in tables if t[2] is not None and docs[t[2]][slice(*t[3])] != t[4]]
    figs = [(s, d) for s, d in figures if not d.exists() or s.read_bytes() != d.read_bytes()]
    total = len(tables) + len(figures)

    if args.check:
        for gen, label in missing:
            print(f"  missing  {label:24s} ({gen.name} is in no manuscript source)")
        for gen, label, where, _, _ in stale:
            print(f"  differs  {label:24s} in {paths.rel(where)}")
        for _, dst in figs:
            print(f"  {'missing' if not dst.exists() else 'differs':8s} {paths.rel(dst)}")
        bad = len(missing) + len(stale) + len(figs)
        if bad:
            print(f"\n{bad} of {total} deliverables out of date -- run: python sync_paper.py")
            return 1
        print(f"all {len(tables)} tables and {len(figures)} figures match the paper repository")
        return 0

    for where in {t[2] for t in stale}:
        doc = docs[where]
        # Replace from the end of the file backwards so earlier spans stay valid.
        for _, label, _, (a, b), text in sorted((t for t in stale if t[2] == where),
                                                key=lambda t: t[3][0], reverse=True):
            doc = doc[:a] + text + doc[b:]
            print(f"  replaced {label} in {paths.rel(where)}")
        where.write_text(doc)
    for src, dst in figs:
        shutil.copyfile(src, dst)
        print(f"  wrote    {paths.rel(dst)}")

    for gen, label in missing:
        print(f"  missing  {label}: {gen.name} is in no manuscript source; "
              f"place it once by hand, then re-run", file=sys.stderr)
    changed = len(stale) + len(figs)
    print(f"\n{changed} of {total} deliverables updated" if changed
          else f"already up to date ({total} deliverables)")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
