#!/usr/bin/env python3
"""Check the active HW manuscript/SI sources without scientific calculations.

This editorial check follows only included sources, so archived drafts do not
produce false positives. Acronym expansion and PDF layout still need review.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def expand(path: Path, root: Path, stack: tuple[Path, ...] = ()) -> str:
    if path in stack:
        raise ValueError(f"Recursive LaTeX input: {path}")
    source = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text())

    def include(match: re.Match[str]) -> str:
        child = Path(match[1])
        if not child.suffix:
            child = child.with_suffix(".tex")
        return expand(root / child, root, (*stack, path))

    return re.sub(r"\\input\{([^}]+)\}", include, source)


def captions(source: str) -> list[str]:
    result = []
    for match in re.finditer(r"\\caption\{", source):
        depth, end = 1, match.end()
        while depth and end < len(source):
            depth += (source[end] == "{") - (source[end] == "}")
            end += 1
        result.append(source[match.end():end - 1])
    return result


def audit(root: Path, name: str) -> dict:
    source = expand(root / name, root)
    body = source.split(r"\begin{thebibliography}")[0]
    errors = []
    labels = re.findall(r"\\label\{([^}]+)\}", source)
    for label in sorted(set(labels)):
        if labels.count(label) > 1:
            errors.append(f"Duplicate label: {label}")
    for match in re.finditer(r"\\label\{((?:tab|fig):[^}]+)\}", source):
        use = re.search(r"\\(?:ref|autoref)\{" + re.escape(match[1]) + r"\}", body)
        if use is None or use.start() >= match.start():
            errors.append(f"Missing preceding callout: {match[1]}")
    for word in ("chart", "manifest", "fingerprint", "owner"):
        if re.search(r"\b" + word + r"s?\b", body, re.I):
            errors.append(f"Editorial jargon: {word}")
    cap_lengths = [len(caption.split()) for caption in captions(body)]
    if any(length > 60 for length in cap_lengths):
        errors.append("Caption exceeds 60 words")
    if re.search(r"\\begin\{center\}\s*(?:\\small\s*)?\\begin\{tabular\}", body):
        errors.append("Unnumbered table")
    # The SI has a self-contained manual bibliography; the main uses BibTeX.
    keys = set(re.findall(r"\\bibitem(?:\[[^]]+\])?\{([^}]+)\}", source))
    cited = {key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", body)
             for key in group.split(",")}
    if keys:
        errors.extend(f"Unresolved citation: {key}" for key in sorted(cited - keys))
        errors.extend(f"Uncited bibliography entry: {key}" for key in sorted(keys - cited))
    return {"source": name, "table_and_figure_count": len(re.findall(
        r"\\label\{(?:tab|fig):", source)), "caption_word_counts": cap_lengths,
        "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    reports = [audit(args.directory.resolve(), name) for name in (
        "hw_h31_communication.tex", "hw_h31_supporting_information.tex")]
    print(json.dumps({"documents": reports, "manual_checks": [
        "First-use acronym definitions", "Scientific main/SI consistency",
        "Rendered PDF layout and mathematical notation"]}, indent=2))
    raise SystemExit(any(report["errors"] for report in reports))


if __name__ == "__main__":
    main()
