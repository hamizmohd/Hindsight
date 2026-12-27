"""Publishing on PyPI happens only when someone starts it, and the page there has working links."""

import importlib.util
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
WORKFLOW = (ROOT / ".github" / "workflows" / "pypi.yml").read_text(encoding="utf-8")


def full_links(text, tag):
    path = ROOT / ".github" / "scripts" / "pypi_readme.py"
    spec = importlib.util.spec_from_file_location("pypi_readme", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.full_links(text, tag)


def test_it_never_publishes_by_itself():
    starts = WORKFLOW.split("\non:\n")[1].split("\npermissions:")[0]
    assert re.findall(r"^  (\w+):", starts, re.M) == ["workflow_dispatch"]
    others = [p for p in (ROOT / ".github" / "workflows").glob("*.yml") if p.name != "pypi.yml"]
    assert others
    for other in others:  # nothing that runs on a push or a tag may upload or start it
        text = other.read_text(encoding="utf-8")
        assert not re.search(r"gh-action-pypi-publish|twine upload|pypi\.yml", text), other.name


def test_it_publishes_this_package_without_a_password():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert f"https://pypi.org/project/{project['name']}/" in WORKFLOW
    assert "id-token: write" in WORKFLOW and "secrets." not in WORKFLOW


def test_links_on_the_page_of_pypi():
    made = full_links("[a](docs/A.md#b) ![p](i.png) [x](https://e.org) [y](#here)", "v9.9.9")
    base = "https://github.com/hamizmohd/Hindsight"
    assert made == (
        f"[a]({base}/blob/v9.9.9/docs/A.md#b) ![p]({base}/raw/v9.9.9/i.png) "
        "[x](https://e.org) [y](#here)"
    )
    readme = full_links((ROOT / "README.md").read_text(encoding="utf-8"), "v9.9.9")
    left = re.findall(r"\]\(([^)]+)\)", readme)
    assert left and all(re.match(r"https?://|#", link) for link in left)
