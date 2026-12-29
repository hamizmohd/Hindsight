"""Who is calling, and what they may do.

API keys look like ``hsk_<id>_<secret>``. Only a SHA-256 of the secret is stored: the secret is
random and long, so a slow password hash would add nothing.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

from .store import Store

ROLES = ("viewer", "router", "submitter", "admin")  # each may do what those before it may
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class Principal:
    name: str
    role: str
    session: str | None = None  # of someone who signed in through a company account

    def may(self, role: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(role)


LOCAL = Principal("local", "admin")
BOOTSTRAP = Principal("bootstrap", "admin")


def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def create_key(
    store: Store, name: str, role: str, actor: str, kind: str = "service"
) -> dict[str, str | None]:
    """Returns the key record with its secret. This is the only time the secret exists here."""
    key_id, secret = secrets.token_hex(8), secrets.token_hex(32)
    record = store.add_key(key_id, name, role, _digest(secret), actor, kind)
    return {**record, "secret": f"hsk_{key_id}_{secret}"}


def authenticate(
    store: Store, authorization: str | None, token: str | None, loopback: bool
) -> Principal | None:
    """None means refuse. A wrong credential is never downgraded to anonymous local access."""
    if authorization is None:
        return LOCAL if not token and loopback else None
    scheme, _, given = authorization.partition(" ")
    if scheme != "Bearer" or not given:
        return None
    if token and hmac.compare_digest(given.encode(), token.encode()):
        return BOOTSTRAP
    parts = given.split("_")
    if len(parts) != 3 or parts[0] != "hsk":
        return None
    found = store.active_key(parts[1])  # read on every request, so revocation is immediate
    # Compare even for an unknown id, so timing does not reveal which ids exist.
    expected = found["secret_sha256"] if found else _digest("")
    if not hmac.compare_digest(_digest(parts[2]), expected) or not found:
        return None
    return Principal(found["name"], found["role"])
