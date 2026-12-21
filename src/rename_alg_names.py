"""
rename_alg_names.py — unify algorithm naming to the DART-* family.

DART-HDP  (system, unchanged)
OPT-HDP   -> DART-Anchor
DICE-HDP  -> DART-Ranker
operator  -> DART-Operator (formalized; bare "DART" kept as shorthand)

Order-sensitive word-boundary replacements over the manuscript .tex files.
Legacy implementation keys (OPT-HDP/DICE-HDP) are preserved in code/artifacts;
this script only changes the manuscript prose/tables.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAN = ROOT / "manuscript_ieee_tse_productline_revision_20260813_hierarchy"


def rename(text: str) -> str:
    # 1. full hyphenated names first (avoid \bOPT\b eating "OPT-HDP")
    text = text.replace("OPT-HDP", "DART-Anchor")
    text = text.replace("DICE-HDP", "DART-Ranker")

    # 2. redundant "OPT anchor" -> "DART-Anchor" (avoid "DART-Anchor anchor")
    text = text.replace("OPT anchor", "DART-Anchor")

    # 3. standalone OPT / DICE (word-boundary, case-sensitive)
    text = re.sub(r"\bOPT\b", "DART-Anchor", text)
    text = re.sub(r"\bDICE\b", "DART-Ranker", text)

    # 4. block-DICE / Block-DICE controls -> Block-Ranker
    text = text.replace("Block-DICE", "Block-Ranker")
    text = text.replace("block-DICE", "block-Ranker")

    # 5. unify remaining space-separated role names to hyphenated canonical names
    text = text.replace("DART Anchor", "DART-Anchor")
    text = text.replace("DART Ranker", "DART-Ranker")
    text = text.replace("DART Operator", "DART-Operator")

    return text


def main():
    changed = []
    for path in sorted(list((MAN / "sections").glob("*.tex")) + list((MAN / "tables").glob("*.tex")) + [MAN / "main.tex"]):
        before = path.read_text(encoding="utf-8")
        after = rename(before)
        if before != after:
            path.write_text(after, encoding="utf-8")
            changed.append(path.name)
    print("changed files:")
    for name in changed:
        print("  ", name)
    print("total:", len(changed))


if __name__ == "__main__":
    main()
