"""Sign-in through a company account."""

import http.client
import json
import logging
import re
from urllib.parse import parse_qs, urlsplit

import pytest
from company import CLIENT, SECRET, company
from fastapi.testclient import TestClient
from tamper import edit
from test_store import BEFORE_KINDS, KINDS_AS_RECORDED

from hindsight import people, sso
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import _without_codes, main
from hindsight.errors import ContractError
from hindsight.sso import Identity, Provider, from_settings, parse_rules
from hindsight.store import Conflict, Store

HERE = "http://localhost"
ROLES = "ml-team=submitter; ml-leads=admin; boss@example.com=admin; *@partner.example=viewer"
OWN = {"Origin": HERE}


@pytest.fixture
def at():
    with company() as made:
        yield made


def provider(at, url=HERE, roles=ROLES, **more):
    return Provider(at.issuer, CLIENT, url, roles, secret=SECRET, **more)


@pytest.fixture
def client(at, tmp_path):
    app = create_app(tmp_path / "a.db", sso=provider(at))
    with TestClient(app, base_url=HERE, follow_redirects=False) as made:
        yield made


def approve(address):
    """What the browser does at the company: returns the way back."""
    parts = urlsplit(address)
    link = http.client.HTTPConnection(parts.netloc, timeout=10)
    link.request("GET", f"{parts.path}?{parts.query}")
    back = link.getresponse().getheader("Location")
    link.close()
    return back


def sign_in(client, then=""):
    started = client.get("/auth/login", params={"next": then})
    assert started.status_code == 303, started.text
    return client.get(approve(started.headers["location"]))


def refused(answer, said):
    assert answer.status_code == 403 and said in answer.text, answer.text
    assert "hindsight=" not in answer.headers.get("set-cookie", "").replace("hindsight-login=", "")


def test_a_sign_in_from_start_to_end(client, at, tmp_path):
    assert client.get("/api/me").status_code == 401  # nobody is a local admin any more
    assert client.get("/auth/options").json() == {"account": "company account"}
    back = sign_in(client, "#/evaluations?project=web")
    assert back.status_code == 303 and back.headers["location"] == "/#/evaluations?project=web"
    cookies = back.headers.get_list("set-cookie")
    (session,) = [c for c in cookies if c.startswith("hindsight=")]
    assert "HttpOnly" in session and "samesite=strict" in session.lower()
    me = client.get("/api/me").json()
    assert (me["name"], me["role"], me["account"]) == ("ana@example.com", "submitter", True)
    assert client.get("/api/keys").status_code == 403
    done = client.post("/api/demo/nothing", headers=OWN)
    assert done.status_code == 404  # allowed, and there is no such demo
    kept = client.cookies["hindsight"]
    assert client.delete("/api/session", headers=OWN).status_code == 204
    client.cookies.set("hindsight", kept, domain="localhost.local")
    assert client.get("/api/me").status_code == 401  # the old cookie is worth nothing
    store = Store(tmp_path / "a.db")
    actions = [e["action"] for e in store.events()]
    assert actions == ["session.ended", "session.started", "person.added"]
    assert store.verify_events()["ok"]
    assert kept not in json.dumps(store.events())


def test_the_secure_form_of_the_cookies(at, tmp_path):
    url = "https://hindsight.example"
    with TestClient(
        create_app(tmp_path / "a.db", sso=provider(at, url)), base_url=url, follow_redirects=False
    ) as client:
        started = client.get("/auth/login")
        back = client.get(approve(started.headers["location"]))
        for answer in (started, back):
            for cookie in answer.headers.get_list("set-cookie"):
                assert cookie.startswith("__Host-") and "Path=/" in cookie
                assert "Secure" in cookie and "HttpOnly" in cookie and "Domain" not in cookie
        assert client.get("/api/me").status_code == 200


def test_another_host_name_starts_at_the_right_one(client):
    there = client.get("http://127.0.0.1/auth/login", params={"next": "#/a b"})
    assert there.headers["location"] == f"{HERE}/auth/login?next=%23/a%20b"


@pytest.mark.parametrize(
    "then", ["//evil.example", "https://evil.example", "/\\evil.example", "javascript:alert(1)"]
)
def test_the_way_back_stays_here(client, then):
    assert sign_in(client, then).headers["location"] == "/"


def test_the_way_back_cannot_add_headers(client):
    where = sign_in(client, "#/a\r\nSet-Cookie: x=y").headers
    assert where["location"].startswith("/#/a%0D%0A") and "x" not in client.cookies


def test_an_answer_that_this_browser_did_not_ask_for(client, at):
    theirs = approve(client.get("/auth/login").headers["location"])
    client.cookies.clear()
    refused(client.get(theirs), "another window")  # someone sent a link to their own sign-in
    client.get("/auth/login")
    refused(client.get(theirs), "another window")
    assert "/token" not in at.requests  # and the code was never used


def test_a_code_works_once(client):
    started = client.get("/auth/login")
    kept = client.cookies["hindsight-login"]
    back = approve(started.headers["location"])
    assert client.get(back).status_code == 303
    client.cookies.clear()
    client.cookies.set("hindsight-login", kept)
    refused(client.get(back), "refused this sign-in")


def test_a_sign_in_that_took_too_long(client, monkeypatch):
    back = approve(client.get("/auth/login").headers["location"])
    kept = {"Cookie": f"hindsight-login={client.cookies['hindsight-login']}"}
    client.cookies.clear()  # a browser would drop it by now, but an attacker keeps it
    real = sso.time.time
    monkeypatch.setattr(sso.time, "time", lambda: real() + 700)
    refused(client.get(back, headers=kept), "too old")


@pytest.mark.parametrize(
    "claims",
    [
        {"iss": "https://other.example"},
        {"aud": "another-app"},
        {"aud": [CLIENT, "another-app"]},
        {"azp": "another-app"},
        {"aud": None},
        {"nonce": "another"},
        {"nonce": None},
        {"exp": 1},
        {"exp": None},
        {"exp": "soon"},
        {"iat": 9_999_999_999},
        {"sub": ""},
        {"sub": None},
        {"sub": 7},
    ],
    ids=str,
)
def test_an_id_token_that_is_not_for_us(client, at, claims):
    at.token = claims
    refused(sign_in(client), "cannot be trusted")
    assert client.get("/api/me").status_code == 401


def test_answers_of_the_login_service_that_are_refused(client, at):
    def back(**answer):
        state = parse_qs(urlsplit(client.get("/auth/login").headers["location"]).query)["state"][0]
        return client.get("/auth/callback", params={"state": state, **answer})

    refused(back(error="access_denied", error_description="<script>"), "did not sign you in")
    refused(back(code="x", iss="https://other.example"), "another login service")
    refused(back(), "cannot be read")
    refused(back(code="made-up"), "refused this sign-in")


@pytest.mark.parametrize(
    ("person", "role"),
    [
        ({"groups": ["ml-leads", "ml-team"]}, "admin"),
        ({"groups": "ml-team"}, "submitter"),
        ({"groups": ["ML-TEAM", "ml-team2"]}, None),
        ({"groups": []}, None),
        ({"groups": None}, None),
        ({"groups": ["boss@example.com"]}, None),  # a group is not an email
        ({"groups": [], "email": "Boss@Example.com"}, "admin"),
        ({"groups": [], "email": "boss@example.com", "email_verified": False}, None),
        ({"groups": [], "email": "boss@example.com", "email_verified": None}, None),
        ({"groups": [], "email": "x@partner.example"}, "viewer"),
        ({"groups": [], "email": "x@partner.example@evil.example"}, None),
        ({"groups": [], "email": "x@evilpartner.example"}, None),
    ],
    ids=str,
)
def test_who_gets_which_role(client, at, person, role):
    at.token = person
    back = sign_in(client)
    if role is None:
        refused(back, "may not use Hindsight")
    else:
        assert client.get("/api/me").json()["role"] == role


def test_groups_that_are_told_only_when_asked(client, at):
    at.token = {"groups": None}
    at.userinfo = {"sub": "u1", "groups": ["ml-leads"], "email": "boss@example.com"}
    sign_in(client)
    me = client.get("/api/me").json()
    assert (me["name"], me["role"]) == ("ana@example.com", "admin")  # the token's own email counts
    at.userinfo = {"sub": "u2", "groups": ["ml-leads"]}
    refused(sign_in(client), "cannot be trusted")


def test_nested_groups(at, tmp_path):
    at.token = {"groups": None, "realm_access": {"roles": ["ml-leads"]}}
    app = create_app(tmp_path / "a.db", sso=provider(at, groups="realm_access.roles"))
    with TestClient(app, base_url=HERE, follow_redirects=False) as client:
        sign_in(client)
        assert client.get("/api/me").json()["role"] == "admin"


def test_a_cookie_alone_cannot_change_anything(client):
    sign_in(client)
    assert client.post("/api/demo/better").status_code == 403
    evil = {"Origin": "https://evil.example"}
    assert client.post("/api/demo/better", headers=evil).status_code == 403
    assert client.delete("/api/session").status_code == 403
    assert client.get("/api/me").status_code == 200


def test_a_wrong_key_is_not_replaced_by_the_cookie(client):
    sign_in(client)
    wrong = {"Authorization": "Bearer hsk_0_0"}
    assert client.get("/api/me", headers=wrong).status_code == 401


def test_a_cookie_means_nothing_when_accounts_are_off(at, tmp_path):
    db = tmp_path / "a.db"
    secret = people.sign_in(Store(db), Identity("i", "s", "ana", "admin"), 1)
    with TestClient(create_app(db, token="t"), base_url=HERE) as client:
        client.cookies.set("hindsight", secret)
        assert client.get("/api/me").status_code == 401
        assert client.get("/auth/options").json() == {"account": None}
        assert client.get("/auth/login").status_code == 404
        assert client.get("/auth/callback").status_code == 404


def test_one_account_keeps_one_name(tmp_path):
    store = Store(tmp_path / "a.db")
    create_key(store, "pipeline", "submitter", "cli")

    def name(subject, wanted, issuer="i"):
        return people.principal(
            store, people.sign_in(store, Identity(issuer, subject, wanted, "submitter"), 1)
        ).name

    assert name("1", "ana") == "ana"
    assert name("1", "bob") == "ana"  # renamed at the company, to approve a model of their own
    assert name("2", "ana") == "ana (2)"
    assert name("1", "ana", "other") == "ana (3)"
    assert name("3", "pipeline") == "pipeline (2)"
    assert name("4", "Local") == "Local (2)"
    with pytest.raises(Conflict, match="company account"):
        create_key(store, "ana", "admin", "cli")
    assert store.verify_events()["ok"]


def test_blocking_works_at_once(client, at, tmp_path):
    sign_in(client)
    store = Store(tmp_path / "a.db")
    (person,) = people.listed(store)
    assert (person["sessions"], person["role"]) == (1, "submitter")
    key = create_key(store, "admin", "admin", "cli")["secret"]
    admin = {"Authorization": f"Bearer {key}"}
    path = f"/api/people/{person['id']}"
    assert client.post(f"{path}/block", headers=OWN).status_code == 403
    assert client.post(f"{path}/block", headers=admin).status_code == 200
    assert client.post(f"{path}/block", headers=admin).status_code == 409
    assert client.get("/api/me").status_code == 401
    refused(sign_in(client), "blocked")
    assert client.get("/api/people", headers=admin).json()[0]["blocked_at"]
    assert client.post(f"{path}/allow", headers=admin).status_code == 200
    assert client.get("/api/me").status_code == 401  # old sessions stay ended
    assert sign_in(client).status_code == 303
    assert client.post("/api/people/none/block", headers=admin).status_code == 404
    assert store.verify_events()["ok"], store.verify_events()


def test_an_admin_cannot_block_themself(client, at):
    at.token = {"groups": ["ml-leads"]}
    sign_in(client)
    (person,) = client.get("/api/people").json()
    answer = client.post(f"/api/people/{person['id']}/block", headers=OWN)
    assert answer.status_code == 409 and "yourself" in answer.text


def test_a_session_ends_by_itself(tmp_path, monkeypatch):
    store = Store(tmp_path / "a.db")
    who = Identity("i", "s", "ana", "viewer")
    secret = people.sign_in(store, who, 1)
    monkeypatch.setattr(people, "now", lambda: "2999-01-01T00:00:00+00:00")
    assert people.principal(store, secret) is None
    people.sign_in(store, who, 1)
    monkeypatch.undo()
    with store.read() as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
    assert store.verify_events()["ok"]


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE sessions SET role = 'admin'",
        "UPDATE sessions SET secret_sha256 = 'x'",
        "UPDATE sessions SET expires_at = '2999-01-01T00:00:00+00:00'",
        "UPDATE people SET name = 'boss'",
        "UPDATE people SET subject = 'other'",
        "UPDATE people SET blocked_at = 'x'",
        "INSERT INTO sessions (id, person_id, role, secret_sha256, created_at, expires_at) "
        "SELECT 'x', id, 'admin', 'y', '', '2999' FROM people",
    ],
)
def test_tampering_shows(tmp_path, change):
    store = Store(tmp_path / "a.db")
    people.sign_in(store, Identity("i", "s", "ana", "viewer"), 1)
    assert store.verify_events()["ok"]
    edit(store, change)
    assert not store.verify_events()["ok"]


@pytest.mark.parametrize(
    ("discovery", "logged"),
    [
        ({"issuer": "https://other.example"}, "calls itself"),
        ({"token_endpoint": "http://plain.example/token"}, "https"),
        ({"authorization_endpoint": "javascript:alert(1)"}, "authorization_endpoint"),
        ({"userinfo_endpoint": "file:///etc/passwd"}, "userinfo_endpoint"),
        ({"token_endpoint": None}, "token_endpoint"),
    ],
    ids=str,
)
def test_a_login_service_that_is_set_up_wrong(client, at, caplog, discovery, logged):
    at.discovery = discovery
    refused(client.get("/auth/login"), "not set up right")
    assert logged in caplog.text


def test_the_secret_does_not_follow_a_redirect(client, at):
    at.discovery = {"token_endpoint": f"{at.issuer}/moved"}
    refused(sign_in(client), "refused this sign-in")
    assert "/token" not in at.requests


def test_a_login_service_that_is_away(tmp_path):
    away = Provider("http://127.0.0.1:1", CLIENT, HERE, ROLES)
    with TestClient(create_app(tmp_path / "a.db", token="t", sso=away), base_url=HERE) as client:
        refused(client.get("/auth/login"), "cannot be reached")
        assert client.get("/api/me", headers={"Authorization": "Bearer t"}).status_code == 200


def test_nothing_secret_is_logged(client, at, caplog):
    caplog.set_level(logging.DEBUG, logger="hindsight")
    started = client.get("/auth/login")
    kept = client.cookies["hindsight-login"]
    client.get(approve(started.headers["location"]))
    at.exchange = lambda *_: (401, {"error": "invalid_client", "error_description": SECRET})
    refused(sign_in(client), "refused this sign-in")
    said = caplog.text
    assert "invalid_client" in said
    assert SECRET not in said and kept not in said
    record = logging.LogRecord("a", 20, "", 0, "%s %s", ("GET", "/auth/callback?code=abc"), None)
    assert _without_codes(record) and record.getMessage() == "GET /auth/callback"


def test_the_settings():
    good = {
        "HINDSIGHT_OIDC_ISSUER": "https://login.example",
        "HINDSIGHT_OIDC_CLIENT_ID": "x",
        "HINDSIGHT_OIDC_ROLES": "*=viewer",
        "HINDSIGHT_URL": "https://hindsight.example/",
    }
    made = from_settings(good)
    assert made.url == "https://hindsight.example" and made.secure and made.hours == 8
    assert from_settings({}) is None
    for change, said in (
        ({"HINDSIGHT_OIDC_ISSUER": ""}, "no effect"),
        ({"HINDSIGHT_OIDC_ISSUER": "http://login.example"}, "https"),
        ({"HINDSIGHT_OIDC_CLIENT_ID": ""}, "CLIENT_ID"),
        ({"HINDSIGHT_OIDC_ROLES": ""}, "who may do what"),
        ({"HINDSIGHT_OIDC_ROLES": "a=owner"}, "group=role"),
        ({"HINDSIGHT_OIDC_ROLES": "=admin"}, "group=role"),
        ({"HINDSIGHT_OIDC_ISSUER": "https://accounts.google.com"}, "everyone"),
        ({"HINDSIGHT_URL": ""}, "HINDSIGHT_URL"),
        ({"HINDSIGHT_URL": "http://hindsight.example"}, "https"),
        ({"HINDSIGHT_URL": "https://hindsight.example/app"}, "no path"),
        ({"HINDSIGHT_OIDC_HOURS": "x"}, "number"),
        ({"HINDSIGHT_OIDC_HOURS": "nan"}, "HOURS"),
        ({"HINDSIGHT_OIDC_SCOPES": "email"}, "openid"),
    ):
        with pytest.raises(ContractError, match=said):
            from_settings({**good, **change})
    assert parse_rules("cn=ml,dc=x=admin; *=viewer", "https://a") == (
        ("cn=ml,dc=x", "admin"),
        ("*", "viewer"),
    )


def test_the_command_line(tmp_path, capsys):
    db = tmp_path / "a.db"
    store = Store(db)
    people.sign_in(store, Identity("i", "s", "ana", "viewer"), 1)
    assert main(["people", "list", "--db", str(db)]) == 0
    person = re.match(r"[0-9a-f]{32}", listed := capsys.readouterr().out)[0]
    assert "viewer" in listed and "ana" in listed
    assert main(["people", "block", person, "--db", str(db)]) == 0
    assert main(["people", "block", person, "--db", str(db)]) == 3
    assert main(["people", "list", "--db", str(db)]) == 0
    assert "blocked" in capsys.readouterr().out
    assert main(["people", "allow", person, "--db", str(db)]) == 0
    assert store.verify_events()["ok"]


def test_an_older_database_is_upgraded(tmp_path):
    db = tmp_path / "a.db"
    store = Store(db)
    create_key(store, "ana", "admin", "cli")
    edit(store, *BEFORE_KINDS)
    edit(store, "DROP TABLE sessions", "DROP TABLE people", "DROP TABLE fallbacks")
    edit(store, "ALTER TABLE router_reports DROP COLUMN fallbacks")
    edit(store, "ALTER TABLE rollouts DROP COLUMN starts")
    edit(store, *(f"ALTER TABLE router_reports DROP COLUMN {c}" for c in ("pending", "due")))
    with store.engine.writing() as raw:
        raw.execute(
            "UPDATE hindsight_version SET version = 11"
            if hasattr(store.engine, "open")
            else "PRAGMA user_version = 11"
        )
    head = store.verify_events
    edit(again := Store(db), KINDS_AS_RECORDED)
    people.sign_in(again, Identity("i", "s", "bob", "viewer"), 1)
    assert [k["name"] for k in again.list_keys()] == ["ana"]
    assert head()["ok"] and again.verify_events()["ok"]
