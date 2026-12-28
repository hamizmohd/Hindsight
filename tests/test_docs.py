"""The pages stay short, their links lead somewhere, and they name the right package."""

import re
import sys
import tomllib
from pathlib import Path

import pytest

from hindsight.database import engine_of
from hindsight.errors import ContractError

ROOT = Path(__file__).parent.parent
PAGES = sorted(
    p
    for p in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "kits").rglob("*.md")]
    if "node_modules" not in p.parts
)
OWN = "https://github.com/hamizmohd/Hindsight/blob/main/"


def text_of(page):
    """Without code, where a bracket is not a link and a # is not a heading."""
    text = page.read_text(encoding="utf-8")
    return re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)


def anchors(page):
    """The names GitHub gives to headings."""
    found = []
    for heading in re.findall(r"^#+ +(.+?) *$", text_of(page), re.M):
        plain = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", heading).lower()
        name = re.sub(r"[^\w\- ]", "", plain).replace(" ", "-")
        repeats = sum(re.fullmatch(re.escape(name) + r"(-\d+)?", f) is not None for f in found)
        found.append(f"{name}-{repeats}" if repeats else name)
    return found


def links(page):
    text = re.sub(r"`[^`\n]*`", "", text_of(page))
    return [
        *re.findall(r"\]\(<?([^)\s>]+)>?\)", text),
        *re.findall(r"^\[[^]]+\]: (\S+)", text, re.M),
    ]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_lead_somewhere(page):
    broken = []
    for link in links(page):
        near = not re.match(r"[a-z]+:", link)
        if not near and not link.startswith(OWN):
            continue  # another site, which a test must not depend on
        place, _, anchor = link.removeprefix(OWN).partition("#")
        start = page.parent if near else ROOT
        target = (start / place).resolve() if place else page
        if not target.exists() or (anchor and anchor not in anchors(target)):
            broken.append(link)
    assert not broken


def test_the_readme_stays_short():
    assert len((ROOT / "README.md").read_text(encoding="utf-8").split()) < 900


def test_install_lines_name_the_package():
    """pip refuses an address that holds a package of another name, and on PyPI the short name
    belongs to another project."""
    name = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"]
    for page in PAGES:
        for line in re.findall(r"^.*pip install.*$", page.read_text(encoding="utf-8"), re.M):
            for wanted in re.findall(r"\bhindsight[\w-]*(?=\[| @|$)", line):
                assert wanted == name, f"{page.name}: {line}"


def test_the_program_names_the_right_package_too(monkeypatch):
    monkeypatch.setitem(sys.modules, "hindsight.postgres", None)  # as if the driver were missing
    name = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"]
    with pytest.raises(ContractError, match=re.escape(f"pip install '{name}[postgres]'")):
        engine_of("postgresql://nowhere/db")


def test_every_page_can_be_found_from_the_readme():
    seen, waiting = set(), [ROOT / "README.md"]
    while waiting:
        page = waiting.pop()
        if page in seen or page.suffix != ".md" or not page.exists():
            continue
        seen.add(page)
        near = [link.partition("#")[0] for link in links(page) if not re.match(r"[a-z]+:", link)]
        waiting += [(page.parent / place).resolve() for place in near if place]
    lost = {p.name for p in (ROOT / "docs").glob("*.md")} - {p.name for p in seen}
    assert lost <= {"SPEC-V2.md"}  # the first build plan, kept for the record
