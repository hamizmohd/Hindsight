import pytest
from fastapi.testclient import TestClient
from test_policies import TEXT

from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.demo import write_demo
from hindsight.store import Store


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://localhost") as client:
        yield client


def body(limit=0.0, **more):
    return {"name": "offers", "policy": TEXT.format(limit), **more}


def test_required_group_saved_cli_report_and_rollout(tmp_path, capsys):
    logs, candidate, policy = write_demo("better", tmp_path / "in")
    original = policy.read_text(encoding="utf-8")
    strict = original.replace(
        "[segments]",
        '[segments]\nrequired = [{column="device", value="watch", metrics=["converted"]}]',
    )
    db = tmp_path / "a.db"
    with TestClient(create_app(db), base_url="http://localhost") as client:
        for text in (original, strict):
            assert client.post("/api/policies", json=body(policy=text)).status_code == 201
        assert "watch" in client.get("/api/policies/default/offers/changes?old=1&new=2").text
    args = ["evaluate", "--logs", logs, "--candidate", candidate, "--saved-policy", "offers@2"]
    assert main([*map(str, args), "--db", str(db)]) == 2
    assert "device=watch" in capsys.readouterr().out
    with TestClient(create_app(db), base_url="http://localhost") as client:
        (item,) = client.get("/api/evaluations").json()
        path = f"/api/evaluations/{item['id']}"
        assert "watch" in client.get(path).json()["report"]["required_group_gaps"][0]
        assert "watch" in client.get(path + "/report.md").text
        assert client.post("/api/rollouts", json={"evaluation_id": item["id"]}).status_code == 409
        assert client.get("/api/audit/verify").json()["ok"]


def test_save_read_and_compare(client):
    assert client.post("/api/policies", json=body()).json()["version"] == 1
    second = client.post("/api/policies", json=body(-0.1, note="Too strict"))
    assert second.status_code == 201 and second.json()["changes"][0]["effect"] == "looser"
    assert client.post("/api/policies", json=body(-0.1)).status_code == 409
    where = "/api/policies/default/offers"
    assert [v["version"] for v in client.get(where).json()] == [2, 1]
    assert client.get("/api/policies?project=default").json()[0]["note"] == "Too strict"
    assert client.get("/api/policies?project=other").json() == []
    (change,) = client.get(f"{where}/changes?old=2&new=1").json()
    assert change["effect"] == "stricter"
    assert client.get(f"{where}/changes?old=1&new=9").status_code == 404
    assert client.get("/api/policies/default/none").status_code == 404
    assert client.post("/api/policies", json=body(policy="x")).status_code == 422


def test_a_viewer_reads_but_does_not_save(tmp_path):
    db = tmp_path / "a.db"
    secret = create_key(Store(db), "vi", "viewer", "cli")["secret"]
    with TestClient(create_app(db, token="t" * 32), base_url="http://localhost") as client:
        headers = {"Authorization": f"Bearer {secret}"}
        assert client.get("/api/policies", headers=headers).status_code == 200
        assert client.post("/api/policies", json=body(), headers=headers).status_code == 403


def test_commands_and_an_evaluation_with_a_saved_policy(tmp_path, capsys):
    logs, candidate, policy = write_demo("better", tmp_path / "in")
    text, looser = policy.read_text(encoding="utf-8"), tmp_path / "looser.toml"
    looser.write_text(text.replace("min_improvement = -0.01", "min_improvement = -0.02", 1))
    end = ["--db", str(tmp_path / "c.db")]

    def run(*words):
        code = main([*map(str, words), *end])
        out = capsys.readouterr()
        return code, out.out + out.err

    assert run("policy", "show", "offers")[0] == 3  # no database yet, and none is made
    assert run("policy", "save", "offers", policy) == (0, "Saved offers, version 1\n")
    code, said = run("policy", "save", "offers", looser, "--note", "Finance agreed")
    assert code == 0 and "-0.01 -> -0.02  (looser)" in said
    assert "Finance agreed" in run("policy", "list")[1]
    assert run("policy", "show", "offers", "--version", 1)[1] == text
    assert "Version 2" in run("policy", "changes", "offers")[1]
    assert "looser" in run("policy", "changes", "offers", 1)[1]
    assert run("policy", "changes", "offers", 1, 1)[1] == "Nothing changed\n"
    files = ("evaluate", "--logs", logs, "--candidate", candidate)
    for wrong in ("offers@x", "offers@9", "none"):
        assert run(*files, "--saved-policy", wrong)[0] == 3
    assert run(*files, "--saved-policy", "offers@1")[0] == 0
    with TestClient(create_app(tmp_path / "c.db"), base_url="http://localhost") as client:
        (item,) = client.get("/api/evaluations").json()
        found = client.get(f"/api/evaluations/{item['id']}").json()["saved_policy"]
    assert (found["name"], found["version"], found["newest"]) == ("offers", 1, 2)
