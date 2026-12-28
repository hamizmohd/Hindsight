"""The interface files: cached safely, complete, and without anything the browser would refuse."""

import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import hindsight
from hindsight.api import create_app
from hindsight.cli import _loopback_sockets
from hindsight.errors import ContractError

STATIC = Path(hindsight.__file__).parent / "static"
INDEX = (STATIC / "index.html").read_text(encoding="utf-8")
MODULES = {p.name: p.read_text(encoding="utf-8") for p in STATIC.glob("*.js")}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "h.db"), base_url="http://localhost") as found:
        yield found


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/app.css"])
def test_unchanged_files_are_not_sent_again(client, path):
    first = client.get(path)
    assert first.headers.get_list("cache-control") == ["no-cache"]
    again = client.get(path, headers={"If-None-Match": f'"other", W/{first.headers["etag"]}'})
    assert (again.status_code, again.content) == (304, b"")
    assert "content-security-policy" in again.headers
    assert client.get(path, headers={"If-None-Match": '"old"'}).content == first.content


def test_versioned_files_are_kept_and_old_versions_are_not(client):
    page = client.get("/").text
    script = re.search(r'src="(/static/v[^/]+/app\.js)"', page)
    assert script and not re.search(r'"/static/(?!v)', page)
    kept = client.get(script[1])
    assert kept.headers.get_list("cache-control") == ["public, max-age=31536000, immutable"]
    old = client.get("/static/v0/app.js")
    assert old.headers.get_list("cache-control") == ["no-cache"]
    assert old.content == kept.content == client.get("/static/app.js").content


def test_starting_does_not_wait_for_the_statistics_library():
    code = (
        "import sys, hindsight.api; print([m for m in sys.modules if m.split('.')[0] == 'scipy'])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_results_are_never_cached(client):
    for path in ("/api/evaluations", "/api/me", "/static/missing.js"):
        assert client.get(path).headers.get_list("cache-control") == ["no-store"]


def test_every_module_is_loaded_at_once():
    preloaded = set(re.findall(r'modulepreload" href="/static/([^"]+)"', INDEX))
    imported = {n for text in MODULES.values() for n in re.findall(r'from "\./([^"]+)"', text)}
    assert preloaded == imported | {"app.js"}
    assert preloaded | {"theme.js"} == set(MODULES)


def test_nothing_the_security_rules_would_stop():
    assert not re.search(r"\sstyle=|\son\w+=|<style|https?://(?!www\.w3\.org)", INDEX)
    for name, text in MODULES.items():
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|\beval\(", text), name
        assert not re.search(r"\bstyle:\s", text), name


def test_imports_name_something_that_exists():
    for name, text in MODULES.items():
        for names, source in re.findall(r'import \{([^}]+)\} from "\./([^"]+)"', text):
            for wanted in (n.split(" as ")[0].strip() for n in names.split(",") if n.strip()):
                exported = rf"export (?:async )?(?:const|function|class) {re.escape(wanted)}\b"
                assert re.search(exported, MODULES[source]), f"{name}: {wanted} from {source}"
                assert len(re.findall(rf"\b{re.escape(wanted)}\b", text)) > 1, f"{name}: {wanted}"


def test_server_answers_on_both_local_addresses():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    found = _loopback_sockets(port)
    assert found
    try:
        assert {s.getsockname()[0] for s in found} <= {"127.0.0.1", "::1"}
        assert _loopback_sockets(port) is None  # a second server gets a clear message instead
    finally:
        for s in found:
            s.close()


def test_a_program_holding_the_ipv6_address_is_reported():
    try:
        other = socket.create_server(("::1", 0), family=socket.AF_INET6)
    except OSError:
        pytest.skip("no IPv6 here")
    with other, pytest.raises(ContractError, match="in use by another program"):
        _loopback_sockets(other.getsockname()[1])


def test_advice_to_judge_a_changed_model_says_on_which_decisions():
    """Judged on the log that it was changed to suit, even a harmful model looks good."""
    advice = MODULES["advice.js"]
    assert "did not learn from" in advice.split("export const FRESH")[1].split("\n")[0]
    for asks in ("Then evaluate the changed model", "judge the changed model"):
        assert "${FRESH}" in advice.split(asks)[1].split(";")[0], asks
    for name in ("service.py", "static/view-rollout.js"):
        text = (STATIC.parent / name).read_text("utf-8")
        for asks in ("valuate a better model", "valuate a newer model"):
            for after in text.split(asks)[1:]:
                words = " ".join(after[:90].replace('"', " ").split())
                assert "did not learn from" in words, (name, asks)
