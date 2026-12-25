"""Rollouts as OpenFeature flags. The shapes follow the published OFREP 0.4 description."""

import pytest
from fastapi.testclient import TestClient
from test_rollout_api import PLAN, approved

from hindsight import service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.sdk import assign
from hindsight.store import Store

FLAGS = "/ofrep/v1/evaluate/flags"
USERS = [f"u{i}" for i in range(60)]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


@pytest.fixture
def rollout(store):
    return service.start_rollout(store, approved(store), PLAN, "ana")["id"]


@pytest.fixture
def client(tmp_path, store):
    with TestClient(create_app(tmp_path / "a.db"), base_url="http://localhost") as client:
        yield client


def user(unit):
    return {"context": {"targetingKey": unit, "country": "CA"}}


def test_a_user_meets_the_same_model_as_with_a_router(client, store, rollout):
    said = {u: client.post(f"{FLAGS}/{rollout}", json=user(u)).json() for u in USERS}
    assert {u: s["variant"] for u, s in said.items()} == {u: assign(u, rollout, 0.2) for u in USERS}
    assert {s["value"] for s in said.values()} == {True, False}
    first = said["u0"]
    assert first["value"] is (first["variant"] == "candidate")
    assert (first["key"], first["reason"]) == (rollout, "SPLIT")
    assert first["metadata"] == {
        "name": first["metadata"]["name"], "state": "running", "share": 0.2, "counts": True,
    }  # fmt: skip


@pytest.mark.parametrize(("state", "value"), [("aborted", False), ("completed", True)])
def test_the_end_of_a_rollout_is_for_everyone(client, store, rollout, state, value):
    with store.write() as db:
        db.execute("UPDATE rollouts SET state = ?", (state,))
    said = [client.post(f"{FLAGS}/{rollout}", json=user(u)).json() for u in USERS[:20]]
    assert {(s["value"], s["reason"], s["metadata"]["counts"]) for s in said} == {
        (value, "STATIC", False)
    }


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"{", "PARSE_ERROR"),
        (b"", "PARSE_ERROR"),
        (b"[" * 100_000, "PARSE_ERROR"),
        (b"[]", "INVALID_CONTEXT"),
        (b"{}", "INVALID_CONTEXT"),
        (b'{"context": 1}', "INVALID_CONTEXT"),
        (b'{"context": {}}', "TARGETING_KEY_MISSING"),
        (b'{"context": {"targetingKey": ""}}', "TARGETING_KEY_MISSING"),
        (b'{"context": {"targetingKey": 5}}', "INVALID_CONTEXT"),
        (b'{"context": {"targetingKey": "\\ud800"}}', "INVALID_CONTEXT"),
    ],
)
def test_a_wrong_question_is_refused_in_the_words_of_the_protocol(client, rollout, content, code):
    for path, key in ((f"{FLAGS}/{rollout}", {"key": rollout}), (FLAGS, {})):
        said = client.post(path, content=content)
        assert said.status_code == 400
        assert said.json() == {
            **key,
            "errorCode": code,
            "errorDetails": said.json()["errorDetails"],
        }


def test_an_unknown_flag(client):
    said = client.post(f"{FLAGS}/none", json=user("u"))
    assert (said.status_code, said.json()["errorCode"]) == (404, "FLAG_NOT_FOUND")


def test_all_flags_at_once_and_only_when_something_changed(client, store, rollout):
    assert client.post(FLAGS, json=user("u0")).json()["flags"] == [
        client.post(f"{FLAGS}/{rollout}", json=user("u0")).json()
    ]
    tag = client.post(FLAGS, json=user("u0")).headers["etag"]
    again = client.post(FLAGS, json=user("u0"), headers={"If-None-Match": tag})
    assert (again.status_code, again.content) == (304, b"")
    service.abort(store, rollout, "x", "ana")
    changed = client.post(FLAGS, json=user("u0"), headers={"If-None-Match": tag})
    assert changed.status_code == 200 and changed.headers["etag"] != tag


def test_a_key_is_needed_in_either_header(tmp_path, store, rollout):
    secret = create_key(store, "web", "viewer", "cli")["secret"]
    app = create_app(tmp_path / "a.db", token="t" * 32)
    with TestClient(app, base_url="http://localhost") as client:

        def status(**headers):
            return client.post(f"{FLAGS}/{rollout}", json=user("u"), headers=headers).status_code

        assert status() == 401
        assert status(Authorization=f"Bearer {secret}") == 200
        assert status(**{"X-API-Key": secret}) == 200
        assert status(**{"X-API-Key": "hsk_1_2"}) == 401
        assert status(**{"X-API-Key": secret, "Authorization": "Bearer x"}) == 401
        assert status(Authorization=f"Bearer {secret}", Origin="https://evil.example") == 403


def test_the_description_of_the_api_still_works(client):
    assert f"{FLAGS}/{{key}}" in client.get("/openapi.json").json()["paths"]
