"""A small login service that follows OpenID Connect, and can be told to misbehave."""

import base64
import hashlib
import json
import secrets
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

CLIENT, SECRET = "hindsight-app", "s3cret/+ with: signs"


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class Company:
    def __init__(self):
        self.person = {"sub": "u1", "email": "Ana@example.com", "email_verified": True}
        self.person["groups"] = ["ml-team"]
        self.token = {}  # changes to the ID token. None removes a claim.
        self.discovery = {}
        self.userinfo = None  # what the userinfo page says, if not everything is in the token
        self.requests = []
        self.codes = {}

    def authorize(self, query):
        code = secrets.token_urlsafe(8)
        self.codes[code] = query
        return query["redirect_uri"] + "?" + urlencode({"code": code, "state": query["state"]})

    def exchange(self, form, authorization):
        pair = base64.b64decode(authorization.removeprefix("Basic ")).decode()
        asked = self.codes.pop(form.get("code"), None)
        name, _, secret = pair.partition(":")
        from urllib.parse import unquote

        if (unquote(name), unquote(secret)) != (CLIENT, SECRET):
            return 401, {"error": "invalid_client", "error_description": f"not {pair}"}
        proof = b64(hashlib.sha256(form.get("code_verifier", "").encode()).digest())
        if (
            asked is None
            or proof != asked["code_challenge"]
            or form["redirect_uri"] != asked["redirect_uri"]
        ):
            return 400, {"error": "invalid_grant"}
        clock = int(time.time())
        claims = {
            "iss": self.issuer,
            "aud": CLIENT,
            "iat": clock,
            "exp": clock + 300,
            "nonce": asked["nonce"],
            **self.person,
            **self.token,
        }
        claims = {k: v for k, v in claims.items() if v is not None}
        token = ".".join(b64(json.dumps(p).encode()) for p in ({"alg": "RS256"}, claims, "x"))
        return 200, {"id_token": token, "access_token": "at", "token_type": "Bearer"}


@contextmanager
def company():
    made = Company()

    class Handler(BaseHTTPRequestHandler):
        def answer(self, code, body, **headers):
            data = json.dumps(body).encode()
            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parts = urlsplit(self.path)
            made.requests.append(parts.path)
            if parts.path == "/.well-known/openid-configuration":
                here = made.issuer
                self.answer(
                    200,
                    {
                        "issuer": here,
                        "authorization_endpoint": f"{here}/authorize",
                        "token_endpoint": f"{here}/token",
                        "userinfo_endpoint": f"{here}/userinfo",
                        **made.discovery,
                    },
                )
            elif parts.path == "/authorize":
                query = {k: v[0] for k, v in parse_qs(parts.query).items()}
                self.answer(302, {}, Location=made.authorize(query))
            elif parts.path == "/userinfo" and self.headers["Authorization"] == "Bearer at":
                self.answer(200, made.userinfo or {"sub": made.person["sub"]})
            elif parts.path == "/moved":
                self.answer(302, {}, Location=f"{made.issuer}/token")
            else:
                self.answer(404, {})

        def do_POST(self):
            made.requests.append(self.path)
            body = self.rfile.read(int(self.headers["Content-Length"])).decode()
            if self.path == "/moved":
                self.answer(302, {}, Location=f"{made.issuer}/token")
                return
            form = {k: v[0] for k, v in parse_qs(body).items()}
            self.answer(*made.exchange(form, self.headers.get("Authorization", "")))

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    made.issuer = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield made
    finally:
        server.shutdown()
        server.server_close()
