import json

import pytest
from fastapi.testclient import TestClient

from hindsight import signing
from hindsight.api import create_app
from hindsight.cli import main


@pytest.fixture
def signed(tmp_path, monkeypatch, capsys):
    """A folder with a key and a signed verdict."""
    monkeypatch.chdir(tmp_path)
    assert main(["signing", "new", "team"]) == 0
    assert "SHA256:" in capsys.readouterr().out
    monkeypatch.setenv(signing.KEY_VARIABLE, "team")
    assert main(["demo", "better", "--out", "."]) == 0
    files = ["--logs", "logs.csv", "--candidate", "candidate.csv", "--policy", "policy.toml"]
    assert main(["evaluate", *files, "--db", "h.db", "--report", "r.json"]) == 0
    assert "Signed with SHA256:" in capsys.readouterr().out
    return tmp_path


def verify(*more, record="r.json"):
    return main(["verify", record, "--public-key", "team.pub", *more])


def test_a_verdict_travels_with_its_proof(signed, capsys):
    assert verify("--logs", "logs.csv", "--candidate", "candidate.csv") == 0
    assert "GENUINE  approve" in capsys.readouterr().out
    assert main(["replay", "r.json", "--logs", "logs.csv", "--candidate", "candidate.csv"]) == 0


def test_what_is_not_genuine_ends_with_code_1(signed, capsys):
    assert verify("--logs", "candidate.csv") == 1
    assert "candidate.csv is not the file it judged" in capsys.readouterr().out
    record = json.loads((signed / "r.json").read_text())
    (signed / "changed.json").write_text(json.dumps({**record, "verdict": "block"}))
    assert verify("--json", record="changed.json") == 1
    assert json.loads(capsys.readouterr().out)["genuine"] is False


def test_a_mistake_is_not_a_forgery(signed, capsys):
    text = (signed / "r.json").read_text()
    (signed / "twice.json").write_text(text.replace("{", '{"verdict": "block",', 1))
    assert verify(record="twice.json") == 3
    assert "names something twice" in capsys.readouterr().err
    assert verify(record="logs.csv") == 3
    assert main(["verify", "r.json", "--public-key", "team"]) == 3  # the secret key
    assert main(["signing", "new", "team"]) == 3


def test_a_server_with_a_broken_key_does_not_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(signing.KEY_VARIABLE, str(tmp_path / "gone"))
    assert main(["serve", "--db", str(tmp_path / "h.db"), "--port", "0"]) == 3
    assert "no signing key gone" in capsys.readouterr().err


def test_the_server_signs_and_never_shows_the_secret(signed):
    import time

    with TestClient(create_app(signed / "s.db"), base_url="http://localhost") as client:
        run = client.post("/api/demo/worse").json()["id"]
        for _ in range(300):
            item = client.get(f"/api/evaluations/{run}").json()
            if item["status"] != "running":
                break
            time.sleep(0.1)
        page = client.get(f"/api/evaluations/{run}/report.html").text
    assert signing.verify(item, signing.parse_public((signed / "team.pub").read_text()))["genuine"]
    assert item["signature"]["fingerprint"] in page
    assert "PRIVATE KEY" not in json.dumps(item)
