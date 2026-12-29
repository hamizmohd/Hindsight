"""The example people can open online: complete, unchangeable, and free of anything private."""

import getpass
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from test_kits import NODE, needs_node

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples" / "online"))
import build  # noqa: E402


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("example") / "site"
    build.build(out)
    return out


@needs_node
def test_every_page_of_the_dashboard_is_answered(site):
    script = Path(__file__).parent / "recorded_check.mjs"
    done = subprocess.run([NODE, script, site], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr


def test_the_page_works_below_any_address(site):
    page = (site / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:src|href)="([^"#]+)"', page)
    assert not [link for link in links if link.startswith("/")]
    files = [link for link in links if link.startswith("static/")]
    assert files and all((site / f).is_file() for f in files)
    assert page.index("recorded.js") < page.index("app.js")  # it must answer the first request
    assert "Content-Security-Policy" in page
    assert not re.search(r"\{[a-z-]+\}", page)


def test_its_links_open_the_right_reports_in_every_recording(site):
    # A link in someone's article must not break when the example is recorded again.
    page = (site / "index.html").read_text(encoding="utf-8")
    answers = json.loads((site / "recording.json").read_text(encoding="utf-8"))["answers"]
    linked = re.findall(r'href="#/(evaluations|rollouts)/(\w+)"', page)
    found = {i: answers[f"/api/{kind}/{i}"]["body"] for kind, i in linked}
    assert found[build.stable("better")]["verdict"] == "approve"
    assert found[build.stable("hidden-harm")]["verdict"] == "block"
    assert found[build.stable("broken-logging")]["verdict"] == "insufficient_evidence"
    assert found[build.stable("stopped")]["state"] == "rolled_back"


def test_it_says_what_was_done_on_purpose_and_what_a_log_needs(site):
    page = " ".join((site / "index.html").read_text(encoding="utf-8").split())
    (only,) = re.findall(r'data-only="([^"]+)">(.*?)</p>', page)
    assert only[0] == f"#/rollouts/{build.stable('stopped')}" and "added on purpose" in only[1]
    assert "partly at random" in page and "the probability of each choice" in page
    history = json.loads((site / "recording.json").read_text(encoding="utf-8"))["answers"]
    visitor = history["/api/me"]["body"]
    assert visitor["role"] == "viewer"
    assert f"Hindsight v{visitor['version']}" in page and "Read-only demo" in page
    stopped = history[f"/api/rollouts/{build.stable('stopped')}"]["body"]
    assert stopped["stage"] == 2  # the third step, where the page says that the harm began


def test_nothing_private_is_published(site):
    text = (site / "recording.json").read_text(encoding="utf-8")
    assert "hsk_" not in text
    for private in (tempfile.gettempdir(), str(Path.home()), str(ROOT)):
        assert json.dumps(private)[1:-1] not in text
    if len(getpass.getuser()) > 4:
        assert getpass.getuser().lower() not in text.lower()


def test_an_existing_folder_is_not_overwritten(tmp_path):
    (tmp_path / "mine.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit, match="not empty"):
        build.build(tmp_path)
    assert (tmp_path / "mine.txt").read_text(encoding="utf-8") == "keep"
