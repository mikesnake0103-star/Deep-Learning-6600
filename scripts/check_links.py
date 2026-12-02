"""Check every relative link (and #heading anchor) in the repository's markdown files.

Run from anywhere:  python scripts/check_links.py   (exit code 1 if a link is broken)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"runs", "data", ".git", ".ipynb_checkpoints", "node_modules"}
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def slug(heading):
    # GitHub's anchor rule: lowercase, drop punctuation (keep - and _), spaces -> hyphens
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def text_outside_code(path):
    return re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)


def anchors(path):
    return {slug(h) for h in re.findall(r"^#+\s+(.*)$", text_outside_code(path), flags=re.M)}


def main():
    files = [p for p in ROOT.rglob("*.md") if not SKIP_DIRS & set(p.relative_to(ROOT).parts)]
    bad, n = [], 0
    for md in sorted(files):
        for target in LINK.findall(text_outside_code(md)):
            if re.match(r"^[a-z]+:", target):  # http:, https:, mailto:
                continue
            n += 1
            path, _, anchor = target.partition("#")
            dest = (md.parent / path).resolve() if path else md
            if not dest.exists():
                bad.append(f"{md.relative_to(ROOT)}: missing file {target}")
            elif anchor and dest.suffix == ".md" and anchor not in anchors(dest):
                bad.append(f"{md.relative_to(ROOT)}: missing anchor {target}")
    print(f"checked {n} relative links in {len(files)} markdown files")
    print("\n".join(bad) if bad else "all links resolve")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
