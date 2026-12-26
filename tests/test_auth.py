import logging

import pytest
from fastapi.testclient import TestClient

from hindsight import __version__
from hindsight.api import create_app
from hindsight.auth import authenticate, create_key
from hindsight.cli import main
from hindsight.errors import ContractError
from hindsight.store import Conflict, Store

BASE = "http://localhost"


def bearer(secret):
    return {"Authorization": f"Bearer {secret}"}


def test_roles_and_one_time_secret(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "a.db"
    with TestClient(create_app(db, token="boot"), base_url=BASE) as client:
        admin = bearer("boot")
        made = {
            role: client.post("/api/keys", json={"name": role, "role": role}, headers=admin).json()
            for role in ("viewer", "submitter", "admin")
        }
        keys = {role: bearer(k["secret"]) for role, k in made.items()}
        assert made["viewer"]["secret"].startswith(f"hsk_{made['viewer']['id']}_")

        def codes(method, path, **kw):
            return [
                client.request(method, path, headers=h, **kw).status_code for h in keys.values()
            ]

        assert codes("GET", "/api/evaluations") == [200, 200, 200]
        assert codes("GET", "/api/audit/verify") == [200, 200, 200]
        assert codes("POST", "/api/demo/nothing") == [403, 404, 404]
        assert codes("POST", "/api/rollouts/x/abort", json={"reason": "r"}) == [403, 404, 404]
        assert codes("GET", "/api/keys") == [403, 403, 200]
        assert codes("POST", "/api/projects", json={"slug": "-", "name": "n"}) == [403, 403, 422]
        assert codes("DELETE", "/api/keys/zzz") == [403, 403, 404]
        me = client.get("/api/me", headers=keys["submitter"]).json()
        assert (me["name"], me["role"], me["auth_required"]) == ("submitter", "submitter", True)

        secrets = [k["secret"].split("_")[2] for k in made.values()]
        shown = client.get("/api/keys", headers=admin).text
        shown += client.get("/api/audit", headers=admin).text + caplog.text
        bad = client.post("/api/keys", json={"name": "x", "role": secrets[0]}, headers=admin)
        assert bad.status_code == 422
        shown += bad.text
        assert not any(s in shown for s in secrets)

        # Revocation applies to the very next request.
        url = f"/api/keys/{made['viewer']['id']}"
        assert client.delete(url, headers=keys["admin"]).status_code == 200
        assert client.get("/api/me", headers=keys["viewer"]).status_code == 401
        assert client.delete(url, headers=admin).status_code == 409
        events = client.get("/api/audit", headers=admin).json()
        assert (events[0]["action"], events[0]["actor"]) == ("key.revoked", "admin")
    stored = b"".join(p.read_bytes() for p in tmp_path.glob("a.db*"))
    assert not any(s.encode() in stored for s in secrets)


def test_local_mode_never_downgrades_a_bad_credential(tmp_path):
    with TestClient(create_app(tmp_path / "a.db"), base_url=BASE) as client:
        assert client.get("/api/me").json() == {
            "name": "local",
            "role": "admin",
            "version": __version__,
            "auth_required": False,
            "inbox": False,
        }
        assert client.get("/api/me", headers=bearer("hsk_ab_cd")).status_code == 401
        assert client.get("/api/me", headers={"Authorization": "Basic x"}).status_code == 401


def test_other_hosts_need_a_credential_even_without_a_token(tmp_path):
    app = create_app(tmp_path / "a.db", allowed_hosts=["gate.example"])
    with TestClient(app, base_url="http://gate.example") as client:
        assert client.get("/api/me").status_code == 401


def test_secret_must_match_its_id(tmp_path):
    store = Store(tmp_path / "a.db")
    first = create_key(store, "one", "viewer", "cli")
    second = create_key(store, "two", "admin", "cli")
    swapped = f"hsk_{second['id']}_{first['secret'].split('_')[2]}"
    for header in (swapped, "hsk__", "hsk_nope_nope", "", "a_b_c"):
        assert authenticate(store, f"Bearer {header}", None, True) is None
    assert authenticate(store, f"Bearer {second['secret']}", "boot", False).name == "two"
    assert authenticate(store, "Bearer boot", "boot", False).name == "bootstrap"
    assert authenticate(store, None, "boot", True) is None


def test_names_and_the_last_admin_key(tmp_path):
    store = Store(tmp_path / "a.db")
    only = create_key(store, "ops", "admin", "cli")
    for name in ("", "local", "Bootstrap", "a\nb"):
        with pytest.raises(ContractError):
            create_key(store, name, "viewer", "cli")
    with pytest.raises(Conflict, match="last admin"):
        store.revoke_key(only["id"], "cli", bootstrap=False)
    create_key(store, "ops2", "admin", "cli")
    store.revoke_key(only["id"], "cli", bootstrap=False)
    with pytest.raises(Conflict):  # a revoked name stays taken in the audit trail
        create_key(store, "ops", "viewer", "cli")
    store.revoke_key(store.list_keys()[1]["id"], "cli", bootstrap=True)


def test_cli_keys_and_audit(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HINDSIGHT_TOKEN", raising=False)
    db = ["--db", str(tmp_path / "a.db")]
    assert main(["audit", "verify", *db]) == 3  # no database yet: never report it as intact
    assert main(["keys", "create", "--name", "ci", "--role", "admin", *db]) == 0
    secret = capsys.readouterr().out.split()[-1]
    assert main(["keys", "list", *db]) == 0
    listed = capsys.readouterr().out
    assert "ci" in listed
    assert secret.split("_")[2] not in listed
    assert main(["keys", "revoke", secret.split("_")[1], *db]) == 3
    assert main(["audit", "verify", *db]) == 0
    with Store(tmp_path / "a.db").write() as raw:
        raw.execute("DROP TRIGGER events_no_update")
        raw.execute("UPDATE events SET actor = 'x'")
    assert main(["audit", "verify", *db]) == 1
    assert "broken at event 1" in capsys.readouterr().out
