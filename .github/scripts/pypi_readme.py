"""Turn the README's links into full addresses, for the page on PyPI.

    python .github/scripts/pypi_readme.py v2.9.0

On GitHub a link such as docs/GUIDE.md leads to a file next to the README. PyPI has no such files,
so there the link must name the release it belongs to. Only the copy that is being built is changed.
"""

import re
import sys
from pathlib import Path

REPOSITORY = "https://github.com/hamizmohd/Hindsight"


def full_links(text: str, tag: str) -> str:
    def full(found: re.Match[str]) -> str:
        picture, words, place = found.groups()
        kind = "raw" if picture else "blob"
        return f"{picture}[{words}]({REPOSITORY}/{kind}/{tag}/{place})"

    # Pictures first: one can stand inside the words of a link.
    near = r"\((?![a-z]+:|#)([^)\s]+)\)"
    text = re.sub(r"(!)\[([^]]*)\]" + near, full, text)
    return re.sub(r"(?<!!)()\[((?:!\[[^]]*\]\([^)]*\)|[^]])*)\]" + near, full, text)


if __name__ == "__main__":
    readme = Path("README.md")
    readme.write_text(
        full_links(readme.read_text(encoding="utf-8"), sys.argv[1]), encoding="utf-8", newline="\n"
    )
