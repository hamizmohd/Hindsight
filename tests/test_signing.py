import json

import pytest

from hindsight import signing
from hindsight.errors import ContractError

REPORT = {"verdict": "approve", "n": 3.0, "effect": 0.1, "tiny": 1e-7, "big": 1e21, "ok": True}


def item(**changes):
    made = {
        **{name: f"some {name}" for name in signing.FIELDS},
        "policy_toml": "name = 'x'",
        "verdict": "approve",
        "report": REPORT,
    }
    return {**made, **changes}


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    folder = tmp_path_factory.mktemp("keys")
    return [(folder / n, signing.new_key(folder / n)) for n in ("ours", "theirs")]


@pytest.fixture(scope="module")
def record(keys):
    return {**item(), "signature": signing.sign(item(), REPORT, keys[0][0])}


def test_a_signed_record_is_genuine(record, keys):
    found = signing.verify(record, [keys[0][1]])
    assert found["genuine"] and found["statement"]["verdict"] == "approve"
    assert found["key"] == signing.fingerprint(keys[0][1])


def test_the_same_record_saved_by_a_browser(record, keys):
    """JavaScript writes 3.0 as 3, 1e-07 as 1e-7 and 1e21 as 1e+21."""
    text = json.dumps(record).replace("3.0", "3").replace("1e-07", "1e-7").replace("1e+21", "1e21")
    assert text != json.dumps(record)
    assert signing.verify(json.loads(text), [keys[0][1]])["genuine"]


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"verdict": "block"}, "verdict"),
        ({"name": "another model"}, "name"),
        ({"origin": "api"}, "origin"),
        ({"logs_sha256": "0"}, "logs_sha256"),
        ({"policy_toml": "name = 'y'"}, "policy"),
        ({"report": {**REPORT, "effect": 0.1000000001}}, "report"),
        ({"report": {**REPORT, "extra": None}}, "report"),
    ],
)
def test_any_change_is_found(record, keys, change, named):
    found = signing.verify({**record, **change}, [keys[0][1]])
    assert not found["genuine"] and found["problem"].endswith(f"changed afterwards: {named}")


def test_the_key_inside_the_record_is_not_trusted(keys):
    forged = {**item(), "signature": signing.sign(item(), REPORT, keys[1][0])}
    assert "not signed with the given key" in signing.verify(forged, [keys[0][1]])["problem"]
    # While keys are being replaced, a file may list the old and the new one.
    assert signing.verify(forged, [k[1] for k in keys])["key"] == signing.fingerprint(keys[1][1])


def test_a_changed_statement_or_signature_is_refused(record, keys):
    seal = record["signature"]
    for part in (
        {**seal, "statement": seal["statement"].replace("approve", "block")},
        {**seal, "signature": "rubbish"},
        {**seal, "signature": ""},
    ):
        assert (
            "not signed" in signing.verify({**record, "signature": part}, [keys[0][1]])["problem"]
        )


def test_a_signature_for_another_purpose_is_refused(record, keys):
    text = record["signature"]["statement"]
    made = signing._call("-Y", "sign", "-f", str(keys[0][0]), "-n", "git", text=text.encode())
    seal = {**record["signature"], "signature": made.stdout.decode()}
    assert not signing.verify({**record, "signature": seal}, [keys[0][1]])["genuine"]


def test_records_without_a_signature(record, keys):
    public = [keys[0][1]]
    assert signing.verify(item(), public)["problem"] == "This record is not signed"
    assert "damaged" in signing.verify({**record, "signature": "x"}, public)["problem"]
    for wrong in ([], {}, {"report": None}):
        with pytest.raises(ContractError, match="not the JSON download"):
            signing.verify(wrong, public)


def test_a_key_is_never_replaced(keys):
    with pytest.raises(ContractError, match="never replaced"):
        signing.new_key(keys[0][0])


def test_keys_that_cannot_be_used(tmp_path, keys):
    with pytest.raises(ContractError, match="no signing key"):
        signing.public_key(tmp_path / "gone")
    locked = tmp_path / "locked"
    made = signing._call("-q", "-t", "ed25519", "-N", "a passphrase", "-f", str(locked))
    assert made.returncode == 0
    with pytest.raises(ContractError, match="no passphrase"):
        signing.public_key(locked)


def test_only_public_keys_are_accepted(keys):
    text = f"# team\n\n{keys[0][1]} a comment\n{keys[1][1]}\n"
    assert signing.parse_public(text) == [k[1] for k in keys]
    for wrong in (keys[0][0].read_text(), "ssh-ed25519 AAAA", "* ssh-ed25519 AAAA", "ssh-rsa !"):
        with pytest.raises(ContractError, match="not a public key"):
            signing.parse_public(wrong)
    with pytest.raises(ContractError, match="empty"):
        signing.parse_public("\n")


def test_a_program_in_the_current_folder_is_not_run(tmp_path, monkeypatch):
    for name in ("ssh-keygen", "ssh-keygen.exe"):
        (tmp_path / name).write_text("planted")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path / "none"))
    monkeypatch.setenv("PATH", f".{signing.os.pathsep}")
    with pytest.raises(ContractError, match="part of OpenSSH"):
        signing._program()


@pytest.fixture
def files(tmp_path):
    from hindsight.demo import write_demo

    return write_demo("better", tmp_path)


def judge(tmp_path, files):
    from hindsight.service import execute, prepare
    from hindsight.store import Store

    store = Store(tmp_path / "h.db")
    job = prepare(store, files[0], files[1], files[2].read_text(encoding="utf-8"), "cli")
    execute(store, job)
    return store, store.get(job.run)


def test_every_recorded_verdict_is_signed_when_a_key_is_set(tmp_path, files, keys, monkeypatch):
    monkeypatch.setenv(signing.KEY_VARIABLE, str(keys[0][0]))
    store, saved = judge(tmp_path, files)
    downloaded = json.loads(json.dumps(saved))
    assert signing.verify(downloaded, [keys[0][1]])["genuine"]
    assert store.verify_events()["ok"]

    monkeypatch.delenv(signing.KEY_VARIABLE)
    files[1].write_text(files[1].read_text() + "\n")  # another file, so a second run
    assert judge(tmp_path, files)[1]["signature"] is None
    assert store.verify_events()["ok"]


def test_a_removed_or_replaced_signature_shows_in_the_audit_trail(
    tmp_path, files, keys, monkeypatch
):
    from hindsight.service import start_rollout

    monkeypatch.setenv(signing.KEY_VARIABLE, str(keys[0][0]))
    store, saved = judge(tmp_path, files)
    for value in (None, "{}"):
        with store.write() as db:
            db.execute("UPDATE evaluations SET signature = ?", (value,))
        assert "has an altered signature" in store.verify_events()["message"]
        with pytest.raises(ContractError, match="altered signature"):
            start_rollout(store, saved["id"], {"decisions_per_unit": 1}, "cli")


def test_a_verdict_that_cannot_be_signed_is_not_recorded(tmp_path, files, monkeypatch):
    from hindsight.store import Store

    monkeypatch.setenv(signing.KEY_VARIABLE, str(tmp_path / "gone"))
    with pytest.raises(ContractError, match="no signing key"):
        judge(tmp_path, files)
    assert Store(tmp_path / "h.db").recent() == []  # found before anything was recorded

    monkeypatch.setattr(signing, "public_key", lambda _: "ssh-ed25519 AAAA")  # lost meanwhile
    with pytest.raises(ContractError, match="could not be signed"):
        judge(tmp_path, files)
    (run,) = Store(tmp_path / "h.db").recent()
    assert (run["status"], run["verdict"]) == ("failed", None)
