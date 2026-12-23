"""Signed verdicts: proof of who issued a verdict, checked with the public key alone.

The audit trail shows that a record was not changed inside one database, and a replay shows that the
numbers follow from the files. Neither says who issued the record. A signature does.

Signing uses `ssh-keygen`, as Git does for commits. It comes with Windows, macOS and most Linux
systems, so there is no cryptography of our own here, and nobody needs Hindsight to check a verdict.

What is signed is a short statement that names the verdict, its inputs and a digest of the whole
report. The digest does not depend on how a program writes numbers: a browser saves 1.0 as 1.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .audit import text_digest
from .errors import ContractError
from .store import canonical, now

KEY_VARIABLE = "HINDSIGHT_SIGNING_KEY"
NAMESPACE = "hindsight-verdict"  # a signature made for another purpose is not valid here
FORMAT = "hindsight-verdict/1"
IDENTITY = "hindsight"
SECONDS = 30
KEY_TYPE = re.compile(r"(ssh|ecdsa|sk-ssh|sk-ecdsa)-[A-Za-z0-9@.-]+")
# Copied from the record into the statement, and compared again when it is checked.
FIELDS = (
    "id",
    "name",
    "project",
    "origin",
    "actor",
    "created_at",
    "logs_sha256",
    "candidate_sha256",
    "rules_id",
)


def _program() -> str:
    """The full path of ssh-keygen. Never one from the current folder, which Windows would try."""
    name = "ssh-keygen.exe" if sys.platform == "win32" else "ssh-keygen"
    folders = os.environ.get("PATH", "").split(os.pathsep)
    if sys.platform == "win32":
        root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        folders.insert(0, os.path.join(root, "System32", "OpenSSH"))
    for folder in folders:
        path = Path(folder) / name
        if path.is_absolute() and path.is_file():
            return str(path)
    raise ContractError("Signatures need ssh-keygen, which is part of OpenSSH. Install it first")


def _call(*args: str, text: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.run(  # noqa: S603 - a full path and a list, never a shell
            [_program(), *args],
            input=text,
            capture_output=True,
            timeout=SECONDS,
            creationflags=hidden,
            start_new_session=True,  # no terminal, so it can never stop to ask for a passphrase
        )
    except subprocess.TimeoutExpired as exc:
        raise ContractError("ssh-keygen did not answer") from exc


def _reason(done: subprocess.CompletedProcess[bytes]) -> str:
    lines = done.stderr.decode(errors="replace").split("\n")
    return " ".join(line.strip(" @\r") for line in lines if line.strip(" @\r"))[:300]


def new_key(path: Path) -> str:
    """Make a key pair at `path` and `path`.pub. Returns the public key."""
    for taken in (path, path.with_name(path.name + ".pub")):
        if taken.exists():
            raise ContractError(f"{taken} already exists. A signing key is never replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    made = _call("-q", "-t", "ed25519", "-N", "", "-C", "hindsight", "-f", str(path))
    if made.returncode:
        raise ContractError(f"Could not make a signing key: {_reason(made)}")
    return public_key(path)


def public_key(path: Path) -> str:
    if not path.is_file():
        raise ContractError(f"There is no signing key {path.name}. Check {KEY_VARIABLE}")
    # -P "" fails at once for a key with a passphrase, instead of asking for it.
    shown = _call("-y", "-P", "", "-f", str(path))
    if shown.returncode:
        raise ContractError(
            f"The signing key {path.name} cannot be used. It must be readable only by you and have "
            f"no passphrase. ssh-keygen says: {_reason(shown)}"
        )
    return parse_public(shown.stdout.decode())[0]


def parse_public(text: str) -> list[str]:
    """The keys in a public key file, one per line, without comments."""
    keys = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        kind, _, rest = line.strip().partition(" ")
        blob = rest.split(" ")[0]
        try:
            raw = base64.b64decode(blob, validate=True)
        except binascii.Error:
            raw = b""
        # The key repeats its own type, which a private key or another file does not.
        if not KEY_TYPE.fullmatch(kind) or raw[4 : 4 + len(kind)] != kind.encode():
            raise ContractError(
                "This is not a public key file. It has lines like 'ssh-ed25519 AAAA...'"
            )
        keys.append(f"{kind} {blob}")
    if not keys:
        raise ContractError("The public key file is empty")
    return keys


def fingerprint(public: str) -> str:
    """The short form of a key that people compare, the same as OpenSSH shows."""
    digest = hashlib.sha256(base64.b64decode(public.split(" ")[1])).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def _plain(value: Any) -> Any:
    """One spelling for every number that JSON programs may write in several ways."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, int | float) and not isinstance(value, bool):
        number = float(value)
        return int(number) if number.is_integer() else number
    return value


def content_digest(report: dict[str, Any]) -> str:
    return text_digest(canonical(_plain(report)))


def _signed_by(statement: str, signature: str, keys: Sequence[str]) -> str | None:
    """Which of the keys made this signature, or None."""
    with tempfile.TemporaryDirectory() as folder:
        allowed, given = Path(folder) / "allowed", Path(folder) / "signature"
        given.write_text(signature, encoding="utf-8", newline="\n")
        for key in keys:
            allowed.write_text(f"{IDENTITY} {key}\n", encoding="utf-8", newline="\n")
            args = ("-f", str(allowed), "-I", IDENTITY, "-n", NAMESPACE, "-s", str(given))
            if _call("-Y", "verify", *args, text=statement.encode()).returncode == 0:
                return key
    return None


def sign(item: dict[str, Any], report: dict[str, Any], key: Path) -> dict[str, str]:
    """Sign the verdict of a saved evaluation."""
    public = public_key(key)
    statement = canonical(
        {
            "format": FORMAT,
            **{name: item[name] for name in FIELDS},
            "policy_sha256": text_digest(item["policy_toml"]),
            "report_sha256": content_digest(report),
            "verdict": report["verdict"],
            "signed_at": now(),
        }
    )
    made = _call("-Y", "sign", "-f", str(key), "-n", NAMESPACE, text=statement.encode())
    signature = made.stdout.decode(errors="replace").replace("\r\n", "\n")
    if made.returncode or _signed_by(statement, signature, [public]) != public:
        raise ContractError(f"The verdict could not be signed: {_reason(made)}")
    return {
        "statement": statement,
        "signature": signature,
        "public_key": public,
        "fingerprint": fingerprint(public),
    }


def configured_key() -> Path | None:
    value = os.environ.get(KEY_VARIABLE)
    return Path(value) if value else None


def verify(record: Any, keys: Sequence[str]) -> dict[str, Any]:
    """Was this record issued by one of these keys, and is it unchanged?

    The public key inside the record is never trusted: anyone could have put it there.
    """
    if not isinstance(record, dict) or not isinstance(record.get("report"), dict):
        raise ContractError("This is not the JSON download of a finished evaluation")

    def answer(problem: str | None, **more: Any) -> dict[str, Any]:
        return {"genuine": problem is None, "problem": problem, **more}

    seal = record.get("signature")
    if not seal:
        return answer("This record is not signed")
    try:
        statement, signature = str(seal["statement"]), str(seal["signature"])
    except (KeyError, TypeError):
        return answer("The signature in this record is damaged")
    try:
        key = _signed_by(statement, signature, keys)
    except UnicodeEncodeError:
        key = None
    if key is None:
        return answer("This record was not signed with the given key, or its signature was changed")
    signed = json.loads(statement)
    if signed.get("format") != FORMAT:
        return answer("This signature has a format that this version does not know")
    try:
        now_says = {
            **{name: record.get(name) for name in FIELDS},
            "policy_sha256": text_digest(str(record.get("policy_toml"))),
            "report_sha256": content_digest(record["report"]),
            "verdict": record.get("verdict"),
        }
    except (ValueError, OverflowError):
        return answer("The report in this record cannot be read")
    changed = [name for name, value in now_says.items() if signed.get(name) != value]
    if changed:
        words = {"report_sha256": "report", "policy_sha256": "policy"}
        names = ", ".join(words.get(c, c) for c in changed)
        return answer(f"The signature is real, but this record was changed afterwards: {names}")
    return answer(None, key=fingerprint(key), statement=signed)
