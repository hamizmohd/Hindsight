"""Sign-in through a company account, with OpenID Connect.

The browser is sent to the company's login page and comes back with a code that is good for one
use. This server exchanges it for an ID token over a TLS connection of its own to the provider.
For exactly this case OpenID Connect Core (3.1.3.7, point 6) lets TLS prove who issued the token,
so its signature is not checked, and no library for it is needed. A token from anywhere else, such
as from the browser, must therefore never be passed to `_claims`.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import http.client
import json
import logging
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

from .errors import ContractError

log = logging.getLogger("hindsight.sso")

ROLES = ("viewer", "submitter", "admin")  # weakest first. Routers use keys.
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
TIMEOUT = 10.0
MAX_ANSWER = 1024**2
KEEP = 3600.0  # seconds before the provider's addresses are read again
PAUSE = 5.0  # seconds before a provider that did not answer is asked again
SKEW = 120.0  # seconds that the clocks may differ
STATE_SECONDS = 600  # to finish signing in
# Everybody can get an account there, so "everyone" would let in the whole world.
PUBLIC = {"accounts.google.com"}


class SignInFailed(Exception):
    """The message is shown to the person who signs in, so it holds no details of the provider."""


@dataclass(frozen=True)
class Identity:
    issuer: str
    subject: str  # never changes and is never given to another person, unlike a name or an email
    name: str
    role: str


@dataclass(frozen=True)
class Started:
    """What the browser must bring back. It is kept in a cookie, so any server can go on."""

    address: str
    cookie: str


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_: Any, **__: Any) -> None:  # the secret goes nowhere else
        return None


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    if not re.fullmatch(r"[A-Za-z0-9_-]*", text):
        raise ValueError("not base64url")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _checked(url: str, what: str, local: bool = True) -> str:
    try:
        parts = urlsplit(url)
        _ = parts.port
    except ValueError as exc:
        raise ContractError(f"{what} is not a valid address") from exc
    if not parts.hostname or "@" in parts.netloc or not all("!" <= c <= "~" for c in url):
        raise ContractError(f"{what} is not a valid address")
    if parts.scheme != "https" and not (
        local and parts.scheme == "http" and parts.hostname in LOOPBACK
    ):
        raise ContractError(f"{what} must start with https://")
    return url


def parse_rules(text: str, issuer: str) -> tuple[tuple[str, str], ...]:
    """`ml-team=submitter; ana@example.com=admin; *=viewer` as pairs."""
    rules = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        who, _, role = (x.strip() for x in part.rpartition("="))
        if not who or role not in ROLES:
            raise ContractError(
                f"HINDSIGHT_OIDC_ROLES: '{part}' must look like group=role, with the role "
                "viewer, submitter or admin"
            )
        if who == "*" and urlsplit(issuer).hostname in PUBLIC:
            raise ContractError(
                "HINDSIGHT_OIDC_ROLES: '*' would let in everyone who has an account there. "
                "Name people, or a company with *@example.com"
            )
        rules.append((who, role))
    if not rules:
        raise ContractError(
            "Set HINDSIGHT_OIDC_ROLES to say who may do what, such as "
            "'ml-team=submitter; ml-leads=admin; *=viewer'"
        )
    return tuple(rules)


def _texts(claims: Mapping[str, Any], name: str) -> frozenset[str]:
    """Groups are a list or one text. Some providers nest them, as in `realm_access.roles`."""
    found: Any = claims.get(name)
    if found is None and "." in name:
        found = claims
        for step in name.split("."):
            found = found.get(step) if isinstance(found, Mapping) else None
    if isinstance(found, str):
        return frozenset({found})
    return frozenset(g for g in found if isinstance(g, str)) if isinstance(found, list) else _NONE


_NONE: frozenset[str] = frozenset()


def _email(claims: Mapping[str, Any]) -> str | None:
    """Only one that the provider has checked. At some providers people type in their own."""
    email = claims.get("email")
    checked = claims.get("email_verified") in (True, "true")
    return email.strip().lower() if checked and isinstance(email, str) and "@" in email else None


class Provider:
    def __init__(
        self,
        issuer: str,
        client_id: str,
        url: str,
        roles: str,
        *,
        secret: str | None = None,
        label: str = "company account",
        groups: str = "groups",
        scopes: str = "openid profile email",
        hours: float = 8.0,
    ):
        self.issuer = _checked(issuer, "HINDSIGHT_OIDC_ISSUER")
        self.url = _checked(url.rstrip("/"), "HINDSIGHT_URL")
        if urlsplit(self.url).path or urlsplit(self.url).query:
            raise ContractError("HINDSIGHT_URL must have no path, as in https://hindsight.example")
        if not client_id:
            raise ContractError("Set HINDSIGHT_OIDC_CLIENT_ID, as the provider gave it to you")
        if not 0 < hours <= 24 * 7:
            raise ContractError("HINDSIGHT_OIDC_HOURS must be more than 0 and at most 168")
        if "openid" not in scopes.split():
            raise ContractError("HINDSIGHT_OIDC_SCOPES must contain openid")
        self.host = urlsplit(self.url).hostname or ""
        self.secure = self.url.startswith("https://")
        self.label, self.hours = label, hours
        self._client, self._secret = client_id, secret
        self._rules = parse_rules(roles, issuer)
        self._groups, self._scopes = groups, scopes
        handlers: list[Any] = [_NoRedirect]
        if urlsplit(issuer).hostname in LOOPBACK:  # a proxy could not reach this computer
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)
        self._guard = threading.Lock()
        self._found: dict[str, Any] | None = None
        self._again = 0.0
        self._busy = threading.BoundedSemaphore(8)

    @property
    def _return(self) -> str:
        return f"{self.url}/auth/callback"

    # Talking to the provider

    def _ask(self, request: urllib.request.Request) -> dict[str, Any]:
        request.add_header("Accept", "application/json")
        request.add_header("User-Agent", "hindsight")
        try:
            with self._opener.open(request, timeout=TIMEOUT) as answer:
                body = answer.read(MAX_ANSWER + 1)
        except urllib.error.HTTPError as exc:
            with exc:
                said = _error_code(exc.read(10_000))
            log.warning("%s answered %s%s", _place(request), exc.code, said)
            raise SignInFailed("The login service refused this sign-in. Try again.") from None
        except (OSError, http.client.HTTPException) as exc:
            log.warning("%s could not be reached: %s", _place(request), exc)
            raise SignInFailed("The login service cannot be reached. Try again shortly.") from None
        try:
            found = json.loads(body) if len(body) <= MAX_ANSWER else None
        except ValueError:
            found = None
        if not isinstance(found, dict):
            log.warning("%s gave an unreadable answer", _place(request))
            raise SignInFailed("The login service gave an answer that cannot be read.")
        return found

    def _addresses(self) -> dict[str, Any]:
        with self._guard:
            if time.monotonic() < self._again:
                if self._found is None:
                    raise SignInFailed("The login service cannot be reached. Try again shortly.")
                return self._found
            self._again = time.monotonic() + PAUSE
            try:
                found = self._discover()
            except SignInFailed:
                if self._found is None:
                    raise
                return self._found  # what was true an hour ago is better than nothing
            self._found, self._again = found, time.monotonic() + KEEP
            return found

    def _discover(self) -> dict[str, Any]:
        address = self.issuer.rstrip("/") + "/.well-known/openid-configuration"
        found = self._ask(urllib.request.Request(address))  # noqa: S310 - https is checked
        local = urlsplit(self.issuer).hostname in LOOPBACK
        try:
            if found.get("issuer") != self.issuer:
                raise ContractError(
                    f"it calls itself '{str(found.get('issuer'))[:200]}'. Set "
                    "HINDSIGHT_OIDC_ISSUER to exactly that if it is right"
                )
            for name in ("authorization_endpoint", "token_endpoint"):
                _checked(str(found.get(name)), name, local)
            if "userinfo_endpoint" in found:
                _checked(str(found["userinfo_endpoint"]), "userinfo_endpoint", local)
        except ContractError as exc:
            log.error("Sign-in is not set up right for %s: %s", self.issuer, exc)
            raise SignInFailed("Sign-in is not set up right. Ask your administrator.") from None
        return found

    # Signing in

    def begin(self, then: str = "") -> Started:
        """`then` is the page to show afterwards."""
        address = self._addresses()["authorization_endpoint"]
        state, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        asked = {
            "response_type": "code",
            "client_id": self._client,
            "redirect_uri": self._return,
            "scope": self._scopes,
            "state": state,
            "nonce": nonce,
            "code_challenge": _b64(hashlib.sha256(verifier.encode()).digest()),
            "code_challenge_method": "S256",
        }
        kept = [state, nonce, verifier, int(time.time()), then]
        joined = "&" if "?" in address else "?"
        return Started(address + joined + urlencode(asked), _b64(json.dumps(kept).encode()))

    def finish(self, cookie: str | None, answer: Mapping[str, str]) -> tuple[Identity, str]:
        """Who signed in, and the page to show. `cookie` comes from the same browser."""
        try:
            state, nonce, verifier, since, then = json.loads(_unb64(cookie or ""))
            fresh = 0 <= time.time() - since + SKEW <= STATE_SECONDS + SKEW
            given = answer.get("state", "").encode()
            ours = hmac.compare_digest(str(state).encode(), given)
        except (ValueError, TypeError, binascii.Error):
            fresh = ours = False
        if not (fresh and ours):  # or someone could sign you in to an account of theirs
            raise SignInFailed("This sign-in is too old, or was started in another window.")
        if answer.get("iss", self.issuer) != self.issuer:
            raise SignInFailed("The answer came from another login service.")
        if "error" in answer:
            log.info("The login service answered %r", answer["error"][:100])
            raise SignInFailed("The login service did not sign you in.")
        if not answer.get("code"):
            raise SignInFailed("The login service gave an answer that cannot be read.")
        if not self._busy.acquire(blocking=False):
            raise SignInFailed("Too many people are signing in. Try again shortly.")
        try:
            tokens = self._exchange(answer["code"], str(verifier))
            claims = self._claims(tokens.get("id_token"), str(nonce))
            claims = self._more(claims, tokens.get("access_token"))
        finally:
            self._busy.release()
        return self._identity(claims), str(then)

    def _exchange(self, code: str, verifier: str) -> dict[str, Any]:
        found = self._addresses()
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self._return,
            "code_verifier": verifier,
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        ways = found.get("token_endpoint_auth_methods_supported") or ["client_secret_basic"]
        if self._secret and "client_secret_basic" in ways:
            pair = f"{quote(self._client, safe='')}:{quote(self._secret, safe='')}"
            headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
        else:
            form["client_id"] = self._client
            if self._secret:
                form["client_secret"] = self._secret
        return self._ask(
            urllib.request.Request(  # noqa: S310 - https is checked
                found["token_endpoint"], urlencode(form).encode(), headers, method="POST"
            )
        )

    def _claims(self, token: Any, nonce: str) -> dict[str, Any]:
        """Only for a token that came straight from the token endpoint."""
        try:
            _, body, _ = str(token).split(".")
            claims = json.loads(_unb64(body))
            audience = claims["aud"] if isinstance(claims["aud"], list) else [claims["aud"]]
            party = claims.get("azp")
            clock = time.time()
            problem = (
                "another issuer"
                if claims["iss"] != self.issuer
                else "another program"
                if self._client not in audience
                or (len(audience) > 1 and party is None)
                or party not in (None, self._client)
                else "another sign-in"
                if not hmac.compare_digest(str(claims.get("nonce", "")).encode(), nonce.encode())
                else "another time"
                if not clock - SKEW < float(claims["exp"]) or float(claims["iat"]) > clock + SKEW
                else "nobody"
                if not isinstance(claims["sub"], str) or not 0 < len(claims["sub"]) <= 255
                else None
            )
        except (ValueError, TypeError, KeyError, AttributeError, binascii.Error):
            problem = "nobody, as it cannot be read"
        if problem:
            log.warning("The login service gave an ID token for %s", problem)
            raise SignInFailed("The login service gave an answer that cannot be trusted.")
        return dict(claims)

    def _more(self, claims: dict[str, Any], access: Any) -> dict[str, Any]:
        """Some providers keep the ID token small and tell the rest only when asked."""
        address = self._addresses().get("userinfo_endpoint")
        complete = _texts(claims, self._groups) and "email" in claims
        if complete or not address or not isinstance(access, str) or not access.isascii():
            return claims
        try:
            found = self._ask(
                urllib.request.Request(  # noqa: S310 - https is checked
                    address, headers={"Authorization": f"Bearer {access.strip()}"}
                )
            )
        except SignInFailed:
            return claims  # it may be enough, and otherwise the rules refuse it
        if found.get("sub") != claims["sub"]:
            log.warning("The login service described another person than the one who signed in")
            raise SignInFailed("The login service gave an answer that cannot be trusted.")
        # An email and whether it was checked belong together, so they come from one place.
        if "email" in claims:
            found = {k: v for k, v in found.items() if k not in ("email", "email_verified")}
        return {**found, **claims}

    def _identity(self, claims: Mapping[str, Any]) -> Identity:
        email, groups = _email(claims), _texts(claims, self._groups)
        domain = f"*@{email.rpartition('@')[2]}" if email else None

        def fits(who: str) -> bool:
            if who == "*":
                return True
            return who.lower() in (email, domain) if "@" in who else who in groups

        earned = [ROLES.index(role) for who, role in self._rules if fits(who)]
        if not earned:
            log.info("Someone signed in who has no role here. Their groups: %d", len(groups))
            raise SignInFailed("Your account may not use Hindsight. Ask your administrator.")
        told = [email, claims.get("preferred_username"), claims.get("name")]
        name = next((t for t in told if isinstance(t, str) and _plain(t)), None)
        mark = hashlib.sha256(claims["sub"].encode()).hexdigest()[:8]
        return Identity(
            self.issuer,
            claims["sub"],
            _plain(name) if name else f"account {mark}",
            ROLES[max(earned)],
        )


def _plain(name: str) -> str:
    return "".join(c for c in name if c.isprintable()).strip()[:90]


def _place(request: urllib.request.Request) -> str:
    return request.full_url.partition("?")[0]


def _error_code(body: bytes) -> str:
    """OAuth names the reason with a fixed word. The rest of the answer may quote secrets."""
    try:
        word = json.loads(body)["error"]
        return f" ({word})" if re.fullmatch(r"[a-z_]{1,60}", word) else ""
    except (ValueError, TypeError, KeyError):
        return ""


def from_settings(env: Mapping[str, str]) -> Provider | None:
    issuer = env.get("HINDSIGHT_OIDC_ISSUER")
    if not issuer:
        if stray := sorted(k for k in env if k.startswith("HINDSIGHT_OIDC_") and env[k]):
            raise ContractError(f"{stray[0]} has no effect without HINDSIGHT_OIDC_ISSUER")
        return None
    if not env.get("HINDSIGHT_URL"):
        raise ContractError(
            "Set HINDSIGHT_URL to the address people use, such as https://hindsight.example"
        )
    try:
        hours = float(env.get("HINDSIGHT_OIDC_HOURS") or 8)
    except ValueError as exc:
        raise ContractError("HINDSIGHT_OIDC_HOURS must be a number") from exc
    return Provider(
        issuer,
        env.get("HINDSIGHT_OIDC_CLIENT_ID", ""),
        env["HINDSIGHT_URL"],
        env.get("HINDSIGHT_OIDC_ROLES", ""),
        secret=env.get("HINDSIGHT_OIDC_CLIENT_SECRET") or None,
        label=env.get("HINDSIGHT_OIDC_LABEL") or "company account",
        groups=env.get("HINDSIGHT_OIDC_GROUPS") or "groups",
        scopes=env.get("HINDSIGHT_OIDC_SCOPES") or "openid profile email",
        hours=hours,
    )
