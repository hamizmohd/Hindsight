"""HTTP API and web interface."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar
from urllib.parse import quote, urlsplit

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.security import HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import cookie_parser
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import (
    __version__,
    approvals,
    flags,
    following,
    models,
    people,
    policies,
    quantiles,
    rechecks,
    service,
)
from .alerts import Alerts
from .audit import scales_of
from .auth import LOOPBACK, Principal, authenticate, create_key
from .bounds import SAFE
from .config import parse_policy
from .database import DatabaseLocked, DatabaseUnavailable, Presence, is_address
from .demo import SCENARIOS, write_demo, write_newer
from .errors import ContractError
from .export import report_html, report_markdown
from .preflight import check_log
from .prepare.align import align
from .prepare.convert import convert
from .prepare.inspect import inspect
from .prepare.read import FORMATS, PACKED, Reading
from .prepare.shape import Recipe
from .service import Job, execute, prepare
from .sso import STATE_SECONDS, Provider, SignInFailed
from .store import MAX_APPROVALS, Conflict, NotFound, Store

log = logging.getLogger("hindsight")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 2 * 1024**3
MAX_POLICY = policies.MAX_TEXT
MAX_JSON = 1024**2  # every body except an upload is small and read into memory
STATIC_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
# Fixed, because the operating system's table can map .js to something browsers refuse.
MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}
MAX_PENDING = 8
WATCH_SECONDS = 5.0  # between looks for routers that went silent
INBOX_SECONDS = 20.0  # between looks for new logs; one must be the same twice to be complete
NEW_LOG = re.compile(r"/api/rechecks/[0-9a-f]{32}/logs")
MAX_FILES = 100  # of one log, such as one a day
UPLOADS = {
    "/api/evaluations",
    "/api/check",
    "/api/import",
    "/api/import/inspect",
    "/api/import/align",
}
MAX_UPLOADS = 4
BODY_IDLE = 30.0  # seconds without a byte before a request is dropped
BODY_GRACE, BODY_RATE = 60.0, 50_000  # then a body must have averaged this many bytes a second
PROXY_HEADERS = frozenset({"forwarded", "x-real-ip", "via"})
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


SESSION, SIGNING_IN = "hindsight", "hindsight-login"


def cookie_name(name: str, sso: Provider) -> str:
    # Browsers accept such a name only from this very host and over HTTPS.
    return f"__Host-{name}" if sso.secure else name


def cookie_of(header: str | None, name: str, sso: Provider) -> str | None:
    return cookie_parser(header or "").get(cookie_name(name, sso))


class _TooLarge(Exception):
    pass


class _Unfinished(Exception):
    """A new log changed while it was copied."""


def _away(exc: DatabaseUnavailable) -> JSONResponse:
    """The message of a lock names a file of the server, which is for its log only."""
    text = "The database cannot be reached. Try again shortly."
    if isinstance(exc, DatabaseLocked):
        text = "The database is locked by another program. Nothing was saved. Try again shortly."
    return JSONResponse({"detail": text}, 503, headers={"Retry-After": "5"})


class GuardMiddleware:
    """Authenticates and bounds a request before its body is read or written to disk."""

    def __init__(
        self,
        app: ASGIApp,
        store: Store,
        token: str | None,
        max_bytes: int,
        sso: Provider | None = None,
    ):
        self.app, self.store, self.token, self.max_bytes = app, store, token, max_bytes
        self.sso = sso
        self.uploading = 0  # bodies being received now, each of which can fill the disk

    async def _refusal(self, scope: Scope, limit: int, upload: bool) -> JSONResponse | None:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        # Without this, any website open in the user's browser could post to localhost.
        origin = headers.get("origin")
        if origin and origin.partition("://")[2] != headers.get("host"):
            return JSONResponse({"detail": "Cross-origin requests are not allowed"}, 403)
        if scope["path"].startswith(("/api/", "/ofrep/")):
            host = urlsplit("//" + headers.get("host", "")).hostname or ""
            # A proxy on this machine makes remote visitors look local, so it needs a token.
            local = host in LOOPBACK and not any(
                name in PROXY_HEADERS or name.startswith("x-forwarded-") for name in headers
            )
            given = headers.get("authorization")
            if given is None and "x-api-key" in headers:  # the other way that flag kits know
                given = f"Bearer {headers['x-api-key']}"
            secret = cookie_of(headers.get("cookie"), SESSION, self.sso) if self.sso else None
            if given is None and secret:
                # Unlike a key, a browser sends a cookie by itself, so a change has to say where
                # it comes from. Every browser does.
                if scope["method"] not in ("GET", "HEAD") and not origin:
                    return JSONResponse({"detail": "The Origin header is missing"}, 403)
                principal = await asyncio.to_thread(people.principal, self.store, secret)
            else:
                principal = await asyncio.to_thread(
                    authenticate, self.store, given, self.token, local and not self.sso
                )
            if principal is None:
                return JSONResponse({"detail": "A valid access token is required"}, 401)
            scope.setdefault("state", {})["principal"] = principal
            scope["state"]["auth_required"] = bool(self.token or self.sso) or not local
            if upload and not principal.may("submitter"):
                return JSONResponse({"detail": "This needs the submitter role"}, 403)
        length = headers.get("content-length", "0")
        if not length.isdigit() or int(length) > limit:
            return JSONResponse({"detail": "Upload is too large"}, 413)
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started, exceeded, stalled, seen = False, False, False, 0
        began = time.monotonic()
        upload = scope["method"] == "POST" and (
            scope["path"] in UPLOADS or NEW_LOG.fullmatch(scope["path"]) is not None
        )
        limit = self.max_bytes if upload else min(self.max_bytes, MAX_JSON)

        async def bounded() -> Message:  # chunked uploads have no content-length
            nonlocal seen, exceeded, stalled
            try:
                message = await asyncio.wait_for(receive(), BODY_IDLE)
            except TimeoutError:
                stalled = True
                raise _TooLarge from None
            seen += len(message.get("body", b""))
            if time.monotonic() - began > BODY_GRACE + seen / BODY_RATE:
                stalled = True
                raise _TooLarge
            if seen > limit:
                exceeded = True
                raise _TooLarge
            return message

        async def secured(message: Message) -> None:
            nonlocal started
            if (exceeded or stalled) and not started:
                raise _TooLarge  # the form parser turned our refusal into a vague 400
            if message["type"] == "http.response.start":
                started = True
                given = message.get("headers", [])
                named = {
                    k.lower() for k, _ in given
                }  # files of the interface set their own caching
                extra = [(k.lower().encode(), v.encode()) for k, v in SECURITY_HEADERS.items()]
                message["headers"] = [*given, *(h for h in extra if h[0] not in named)]
            await send(message)

        try:
            refusal = await self._refusal(scope, limit, upload)
        except DatabaseUnavailable as exc:  # a key cannot be checked. This is outside the app
            log.error("%s", exc)
            refusal = _away(exc)
        if refusal:
            await refusal(scope, receive, secured)
            return
        if upload and self.uploading >= MAX_UPLOADS:
            busy = JSONResponse({"detail": "Too many uploads at once. Try again shortly."}, 429)
            await busy(scope, receive, secured)
            return
        self.uploading += upload  # one event loop, so no lock is needed
        try:
            await self.app(scope, bounded, secured)
        except _TooLarge:
            if started:
                raise
            status, text = (408, "The upload stalled") if stalled else (413, "Upload is too large")
            exceeded = stalled = False
            await JSONResponse({"detail": text}, status)(scope, receive, secured)
        finally:
            self.uploading -= upload


# The middleware decides who may enter. This only tells the API description how to sign in.
BEARER = HTTPBearer(auto_error=False, description="An API key, or the HINDSIGHT_TOKEN value")


def require(role: str) -> Callable[..., Principal]:
    def check(request: Request, _: Annotated[Any, Depends(BEARER)] = None) -> Principal:
        principal: Principal = request.state.principal
        if not principal.may(role):
            raise HTTPException(403, f"This needs the {role} role")
        return principal

    return check


# Log, candidate, policy text and, optionally, recent traffic.
Files = tuple[Path, Path, str, Path | None]

Many = Annotated[list[UploadFile], File(min_length=1, max_length=MAX_FILES)]

Viewer = Annotated[Principal, Depends(require("viewer"))]
RouterRole = Annotated[Principal, Depends(require("router"))]
Submitter = Annotated[Principal, Depends(require("submitter"))]
Admin = Annotated[Principal, Depends(require("admin"))]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _encodable(cls, value: Any) -> Any:
        try:
            json.dumps(value, ensure_ascii=False, default=str).encode()
        except UnicodeEncodeError as exc:
            raise ValueError("text contains characters that cannot be stored") from exc
        return value


class Problem(BaseModel):
    detail: str


ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": Problem, "description": "No valid key or token"},
    403: {"model": Problem, "description": "The role is too low, or a cross-origin request"},
    404: {"model": Problem, "description": "Nothing has this id"},
    409: {"model": Problem, "description": "Not possible in the current state"},
    413: {"model": Problem, "description": "The body is too large"},
    422: {"model": Problem, "description": "The input is not usable; `detail` says why"},
}


class NewProject(_Body):
    slug: str
    name: str


class NewPolicy(_Body):
    project: str = Field(default="default", max_length=63)
    name: str
    policy: str
    note: str = ""


class HowToRead(_Body):
    encoding: Literal["utf-8", "windows-1252", "utf-16"] = "utf-8"
    table: str | None = None
    skip_bad: bool = False


class HowToImport(HowToRead):
    rename: dict[str, str] = {}
    probabilities: str | None = None
    yes_no: list[str] = []
    one_hot: list[str] = []
    drop: list[str] = []
    sort: str | None = None


Told = TypeVar("Told", bound=_Body)


def told(kind: type[Told], text: str) -> Told:
    """Settings that travel as JSON in a form, next to files."""
    try:
        return kind.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(map(str, first["loc"])) or "how"
        raise ContractError(f"{where}: {first['msg']}") from exc


class Passing(FileResponse):
    """A file made for one answer. Its folder goes away even if the reader does so first."""

    def __init__(self, path: Path, folder: Path, left_out: int = 0):
        super().__init__(
            path, media_type="text/csv; charset=utf-8", headers={"X-Left-Out": str(left_out)}
        )
        self.folder = folder

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await asyncio.to_thread(shutil.rmtree, self.folder, ignore_errors=True)


class RolloutBounds(_Body):
    """What the plan of a rollout may be at most, or at least. See `hindsight.bounds`.

    A bound that is left out stays as it is.
    """

    max_first_share: float = Field(SAFE.max_first_share, strict=True)
    min_units_per_stage: int = Field(SAFE.min_units_per_stage, strict=True)
    max_alpha: float = Field(SAFE.max_alpha, strict=True)
    max_fallback_share: float = Field(SAFE.max_fallback_share, strict=True)


class ProjectRules(_Body):
    """What is left out stays as it is. Bounds of null go back to the default."""

    approvals_needed: int | None = Field(None, strict=True, ge=0, le=MAX_APPROVALS)
    rollout_bounds: RolloutBounds | None = None


class Approval(_Body):
    """The bounds that the report showed. If they have changed since, nothing is approved."""

    bounds: RolloutBounds | None = None


class NewKey(_Body):
    name: str
    role: Literal["viewer", "router", "submitter", "admin"]
    kind: Literal["person", "service"] = "service"  # only persons can approve


class KeyKind(_Body):
    kind: Literal["person", "service"]


class NewRollout(_Body):
    evaluation_id: str
    plan: dict[str, Any] | None = None


Number = Annotated[float, Field(strict=True)]  # JSON numbers only, not "1" or true


class Arm(_Body):
    assigned: int | None = Field(None, strict=True)
    decisions: int | None = Field(None, strict=True)
    reported: int | None = Field(None, strict=True)
    decision_squares: int | None = Field(None, strict=True)
    decision_products: list[Number] | None = Field(None, max_length=20)
    count: int = Field(strict=True, ge=0, description="New units, such as users, since the last")
    total: list[Number] = Field(
        max_length=20,
        description="One sum per metric, in the order of the rollout's `metrics`. Another order "
        "cannot be noticed",
    )
    total_squares: list[Number] = Field(
        max_length=20, description="The same for the square of each unit's result"
    )


Count = Annotated[int, Field(ge=0, le=2**53)]


class RouterReport(_Body):
    router: str = Field(pattern=r"^[0-9a-f]{32}$")
    state: Literal["running", "completed", "rolled_back", "aborted", "unknown"]
    share: float = Field(ge=0, le=1)
    candidate: Count
    control: Count
    without_id: Count = 0
    fallbacks: Count | None = None  # routers that cannot tell, or are older, leave it out
    pending: Count = 0  # sent to the new model, but not known yet whether they reached it
    max_age: float = Field(gt=0, le=86400)
    name: str | None = Field(None, pattern=r"^[^\x00-\x1f\x7f]{1,100}$")
    leaving: bool = False


class Observation(_Body):
    key: str
    candidate: Arm
    control: Arm
    stage: int | None = None  # refuses data gathered for a stage that has since ended


class Abort(_Body):
    reason: str


class Simulate(_Body):
    effect: Literal["good", "harmful"]


class NewRecheck(_Body):
    evaluation_id: str
    every_days: int = Field(default=7, strict=True, ge=1, le=rechecks.MAX_DAYS)
    folder: str | None = None


def _uploads_of(db: Path | str) -> Path:
    """Where files wait to be judged. They stay on this computer, whatever the database is."""
    if not is_address(db):
        return Path(db).with_name(Path(db).name + "-uploads")
    mark = hashlib.sha256(str(db).encode()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"hindsight-{mark}-uploads"


def _own(folder: Path) -> None:
    """The folder for temporary files is shared on some systems, and logs are private."""
    try:
        folder.mkdir(mode=0o700, exist_ok=True)
        safe = not folder.is_symlink() and (
            not hasattr(os, "getuid") or folder.stat().st_uid == os.getuid()
        )
    except OSError:
        safe = False
    if not safe:
        raise ContractError(f"The folder for uploads is not usable by this server alone: {folder}")


def create_app(
    db: Path | str,
    token: str | None = None,
    allowed_hosts: list[str] | None = None,
    max_upload: int = MAX_UPLOAD,
    webhook: str | None = None,
    webhook_secret: str | None = None,
    inbox: Path | None = None,
    sso: Provider | None = None,
) -> FastAPI:
    store = Store(db)
    alerts = Alerts(store, webhook, webhook_secret) if webhook else None
    # One worker: evaluations are CPU-bound and already use every core through BLAS.
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluate")
    slots = threading.BoundedSemaphore(MAX_PENDING)
    shared = _uploads_of(db)  # by the servers on this computer
    unclosed: set[str] = set()  # runs that ended while the database could not be written

    def watch(leaving: threading.Event, server: Presence) -> None:
        awake = datetime.now(UTC)
        while not leaving.wait(WATCH_SECONDS):
            try:
                server.keep()
                store.fail_interrupted()
                following.watch(store, awake)
                rechecks.watch(store, awake)
            except Exception:  # a busy database now must not end the watch for good
                log.exception("Could not look for stopped servers, silent routers and missing logs")

    def collect(leaving: threading.Event, server: Presence, root: Path) -> None:
        before: dict[tuple[str, str], str] = {}
        while not leaving.wait(INBOX_SECONDS):
            try:
                before = take_new_logs(root, before) if server.leads("inbox") else {}
            except Exception:  # a network folder may be away for a while
                log.exception("Could not look for new logs")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        server = store.join()
        try:
            if is_address(db):
                _own(shared)
            clean_up(server)
            store.fail_interrupted()
            if alerts:
                await asyncio.to_thread(alerts.start)
            # The first evaluation should not wait for it, and neither should the first page.
            threading.Thread(target=quantiles.load, name="load", daemon=True).start()
            leaving = threading.Event()
            threading.Thread(
                target=watch, args=(leaving, server), name="routers", daemon=True
            ).start()
            if inbox:
                threading.Thread(
                    target=collect, args=(leaving, server, inbox), name="logs", daemon=True
                ).start()
            yield
            leaving.set()
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
            if alerts:
                await asyncio.to_thread(alerts.stop)
        finally:
            shutil.rmtree(shared / server.id, ignore_errors=True)
            server.close()
            store.close()

    app = FastAPI(
        title="Hindsight",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        responses=ERRORS,
    )
    app.add_middleware(GuardMiddleware, store=store, token=token, max_bytes=max_upload, sso=sso)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[
            "127.0.0.1",
            "localhost",
            "[::1]",
            *(allowed_hosts or []),
            *([sso.host] if sso else []),
        ],
    )

    @app.exception_handler(ContractError)
    async def refused(_: Request, exc: ContractError) -> JSONResponse:
        status = 404 if isinstance(exc, NotFound) else 409 if isinstance(exc, Conflict) else 422
        return JSONResponse({"detail": str(exc)}, status)

    @app.exception_handler(DatabaseUnavailable)
    async def away(_: Request, exc: DatabaseUnavailable) -> JSONResponse:
        log.error("%s", exc)
        return _away(exc)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default echoes the input back, which could repeat a secret and cannot encode NaN.
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'][1:])) or 'body'}: {e['msg']}" for e in exc.errors()[:5]
        )
        return JSONResponse({"detail": f"Invalid request: {problems}"}, 422)

    def run(job: Job) -> None:
        try:
            execute(store, job)
        except ContractError:
            pass  # recorded in the audit log and shown to the user
        except Exception:
            log.exception("Evaluation %s crashed", job.run)
        else:
            return
        unclosed.add(job.run)
        close_runs()

    def clean_up(server: Presence) -> None:
        """A killed server leaves customer data behind."""
        with store.read() as snapshot:
            for left in shared.iterdir() if shared.is_dir() else ():
                if not server.alive(snapshot, left.name):
                    shutil.rmtree(left, ignore_errors=True)

    def own_folder() -> Path:
        if store.server is None:
            raise RuntimeError("The server has not started")
        folder = shared / store.server.id
        for place in (shared, folder):
            place.mkdir(mode=0o700, exist_ok=True)
        return folder

    def close_runs() -> None:
        """A full disk or a locked file can keep a finished run open. It would never end and would
        hold a slot of the candidate budget, so closing it is tried again on the next request."""
        for name in tuple(unclosed):
            try:
                store.fail(name, "The result could not be saved. Submit it again.", True)
            except Exception:
                log.warning("Run %s is still open: the database cannot be written", name)
            else:
                unclosed.discard(name)

    def submit(
        fill: Callable[[Path], Files],
        origin: str,
        project: str,
        actor: str,
        batch: rechecks.Batch | None = None,
    ) -> dict[str, str]:
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Too many evaluations are waiting. Try again shortly.")
        folder = Path(tempfile.mkdtemp(dir=own_folder()))

        def release() -> None:
            shutil.rmtree(folder, ignore_errors=True)
            slots.release()

        job: Job | None = None
        close_runs()
        try:
            logs, candidate, policy, recent = fill(folder)
            job = prepare(
                store,
                logs,
                candidate,
                policy,
                origin,
                project=project,
                actor=actor,
                recent=recent,
                batch=batch,
            )
            future = pool.submit(run, job)
        except ContractError:
            release()
            raise
        except BaseException:
            try:
                if job:
                    store.fail(job.run, "The server is shutting down. Submit this again.", True)
            finally:
                release()
            raise

        def done(finished: Future[None]) -> None:
            try:
                if finished.cancelled():
                    store.fail(job.run, "The server stopped before this evaluation began.", True)
            finally:
                release()

        future.add_done_callback(done)
        return {"id": job.run}

    def take_new_logs(root: Path, before: dict[tuple[str, str], str]) -> dict[tuple[str, str], str]:
        """Judge at most one new log of each series, so that people need not wait behind many."""
        seen, busy = {}, set[str]()
        for new in rechecks.arrived(store, root):
            batch, key = new.batch, (new.batch.recheck, new.batch.name)
            seen[key] = batch.signature
            if before.get(key) != batch.signature or batch.recheck in busy:
                continue
            try:
                if new.problem:
                    raise ContractError(new.problem)
                project, policy, origin = rechecks.rules(store, batch.recheck)

                def fill(folder: Path, new: rechecks.Arrived = new, policy: str = policy) -> Files:
                    copies = {}
                    for kind, path in new.files.items():
                        copies[kind] = folder / f"{kind}{path.suffix.lower()}"
                        shutil.copyfile(path, copies[kind])
                    if rechecks.signature(new.files) != new.batch.signature:
                        raise _Unfinished
                    return copies["logs"], copies["candidate"], policy, copies.get("recent")

                kind = "demo" if origin == "demo" else "api"
                submit(fill, kind, project, "system", batch)
                busy.add(batch.recheck)
            except ContractError as exc:
                # A server that lost its connection may still have taken this log.
                if not isinstance(exc, Conflict) or not rechecks.taken(store, batch):
                    rechecks.refuse(store, batch, str(exc))
            except _Unfinished:
                pass  # looked at again next time
            except HTTPException:
                break  # too many evaluations are waiting already
            except OSError:  # another program may still hold the file
                log.warning("Could not read the new log '%s' yet", batch.name)
        return seen

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", responses={503: {"description": "The database cannot be reached"}})
    def ready() -> dict[str, str]:
        """For a load balancer: whether this server can answer, not only whether it runs."""
        with store.read() as snapshot:
            snapshot.execute("SELECT 1").fetchone()
        return {"status": "ready"}

    # Plain functions run in a worker thread, so the database and file hashing never block
    # the event loop.
    @app.get("/api/me")
    def me(request: Request, who: Viewer) -> dict[str, Any]:
        return {
            "name": who.name,
            "role": who.role,
            "version": __version__,
            "auth_required": request.state.auth_required,
            "account": who.session is not None,
            "inbox": inbox is not None,
        }

    @app.get("/api/scenarios")
    def scenarios(_: Viewer) -> list[dict[str, str]]:
        return [
            {"id": k, "title": s.title, "description": s.description} for k, s in SCENARIOS.items()
        ]

    @app.get("/api/projects")
    def projects(_: Viewer) -> list[dict[str, Any]]:
        return store.projects()

    @app.post("/api/projects", status_code=201)
    def new_project(body: NewProject, who: Admin) -> dict[str, Any]:
        return store.add_project(body.slug, body.name, who.name)

    @app.patch("/api/projects/{slug}")
    def change_project(slug: str, body: ProjectRules, who: Admin) -> dict[str, Any]:
        """How many people besides the submitter must approve a model before its rollout, and how
        bold the plan of that rollout may be."""
        given = body.rollout_bounds
        reset = given is None and "rollout_bounds" in body.model_fields_set
        if body.approvals_needed is None and given is None and not reset:
            raise ContractError("Say what to change: approvals_needed or rollout_bounds")
        store.set_rules(
            slug,
            who.name,
            approvals=body.approvals_needed,
            limits=given.model_dump(exclude_unset=True) if given else None,
            reset=reset,
        )
        return next(p for p in store.projects() if p["slug"] == slug)

    @app.get("/api/policies")
    def saved_policies(
        _: Viewer, project: Annotated[str | None, Query(max_length=63)] = None
    ) -> list[dict[str, Any]]:
        """The newest version of every saved policy."""
        return policies.listed(store, project)

    @app.post("/api/policies", status_code=201)
    def save_policy(body: NewPolicy, who: Submitter) -> dict[str, Any]:
        return policies.save(store, body.project, body.name, body.policy, who.name, body.note)

    @app.get("/api/policies/{project}/{name}")
    def policy_history(project: str, name: str, _: Viewer) -> list[dict[str, Any]]:
        """Every version, newest first, with what each one changed."""
        return policies.history(store, project, name)

    @app.get("/api/policies/{project}/{name}/changes")
    def policy_changes(
        project: str,
        name: str,
        _: Viewer,
        old: Annotated[int, Query(ge=1, le=10**9)],
        new: Annotated[int, Query(ge=1, le=10**9)],
    ) -> list[dict[str, str]]:
        return policies.compare(store, project, name, old, new)

    @app.get("/api/approvals")
    def waiting(who: Viewer) -> list[dict[str, Any]]:
        """Models that passed and still need approvals."""
        return approvals.waiting(store, who.name)

    @app.post("/api/evaluations/{run_id}/approval", status_code=201)
    def approve(run_id: str, who: Submitter, body: Approval | None = None) -> dict[str, Any]:
        shown = body.bounds if body else None
        seen = shown.model_dump() if shown else None
        return approvals.approve(store, run_id, who.name, seen)

    @app.delete("/api/evaluations/{run_id}/approval")
    def withdraw(run_id: str, who: Submitter) -> dict[str, Any]:
        return approvals.withdraw(store, run_id, who.name)

    @app.get("/api/evaluations")
    def recent(
        _: Viewer,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        project: Annotated[str | None, Query(max_length=63)] = None,
        verdict: Literal["approve", "block", "insufficient_evidence"] | None = None,
        q: Annotated[str | None, Query(max_length=200)] = None,
        before: Annotated[int | None, Query(ge=0, le=2**62)] = None,
    ) -> list[dict[str, Any]]:
        return store.recent(limit, project=project, verdict=verdict, q=q, before=before)

    def found(run_id: str) -> dict[str, Any]:
        item = store.get(run_id)
        if item is None:
            raise HTTPException(404, "No such evaluation")
        return item

    @app.get("/api/evaluations/{run_id}")
    def one(run_id: str, who: Viewer) -> dict[str, Any]:
        close_runs()
        item = found(run_id)
        release = approvals.view(store, item["id"], who.name)
        return {
            **item,
            "scales": scales_of(item["report"] or {}),
            "release": release,
            "saved_policy": policies.matching(store, item["id"]),
            "rechecks": rechecks.about(store, item["id"]),
        }

    def download(run_id: str, kind: str, media: str, make: Callable[[dict[str, Any]], str]
    ) -> Response:  # fmt: skip
        item = found(run_id)
        if item["status"] != "done":
            raise HTTPException(409, "Only a finished evaluation has a report")
        name = f"hindsight-{item['id']}.{kind}"  # the stored id, never the request path
        return Response(
            make(item),
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/api/evaluations/{run_id}/report.md")
    def markdown(run_id: str, _: Viewer) -> Response:
        return download(run_id, "md", "text/markdown; charset=utf-8", report_markdown)

    @app.get("/api/evaluations/{run_id}/report.html")
    def html_report(run_id: str, _: Viewer) -> Response:
        return download(run_id, "html", "text/html; charset=utf-8", report_html)

    @app.get("/api/models/{project}")
    def model(
        project: str, name: Annotated[str, Query(min_length=1, max_length=200)], _: Viewer
    ) -> dict[str, Any]:
        """Every verdict and rollout of the model with this name, and how its rules changed."""
        close_runs()
        return models.story(store, project, name)

    def known_fields(*allowed: str) -> Any:
        """A misspelt optional field must not be dropped: it would file the run in the wrong
        project, or skip the comparison with recent traffic."""

        async def check(request: Request) -> None:
            unknown = sorted(set(await request.form()) - set(allowed))
            if unknown:
                raise HTTPException(422, f"Unknown form fields: {', '.join(unknown[:5])}")

        return Depends(check)

    @app.post(
        "/api/evaluations",
        status_code=202,
        dependencies=[known_fields("logs", "candidate", "policy", "project", "recent")],
    )
    def create(
        logs: UploadFile,
        candidate: UploadFile,
        policy: UploadFile,
        who: Submitter,
        project: Annotated[str, Form(max_length=63)] = "default",
        recent: UploadFile | None = None,
    ) -> dict[str, str]:
        text = policy.file.read(MAX_POLICY + 1)
        if len(text) > MAX_POLICY:
            raise HTTPException(413, "Policy file is too large")

        def fill(folder: Path) -> Files:
            files = keep(folder, logs, candidate, recent)
            try:
                decoded = text.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ContractError("Policy must be UTF-8 text") from exc
            return files[0], files[1], decoded, files[2]

        return submit(fill, "api", project, who.name)

    def keep(
        folder: Path, logs: UploadFile, candidate: UploadFile, recent: UploadFile | None
    ) -> tuple[Path, Path, Path | None]:
        paths = []
        given = [("logs", logs), ("candidate", candidate)]
        if recent is not None and recent.filename:  # browsers send an empty part when unused
            given.append(("recent", recent))
        for stem, upload in given:
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in {".csv", ".parquet"}:
                raise ContractError(f"{stem}: use a .csv or .parquet file")
            path = folder / f"{stem}{suffix}"  # never the client's file name
            with path.open("wb") as out:
                shutil.copyfileobj(upload.file, out, 1 << 20)
            paths.append(path)
        return paths[0], paths[1], paths[2] if len(paths) > 2 else None

    @app.get("/api/rechecks")
    def series(
        _: Viewer,
        project: Annotated[str | None, Query(max_length=63)] = None,
        active: bool = False,
    ) -> list[dict[str, Any]]:
        """Models that are judged again on newer logs, with their newest results."""
        return rechecks.listed(store, project, active)

    @app.post("/api/rechecks", status_code=201)
    def new_series(body: NewRecheck, who: Submitter) -> dict[str, Any]:
        """Judge the model of this evaluation again on every new log, under the same rules."""
        if body.folder is not None and inbox is None:
            raise Conflict(
                "This server does not look for logs in a folder. Set HINDSIGHT_INBOX and restart "
                "it, or leave the folder out and send the logs."
            )
        return rechecks.start(
            store,
            body.evaluation_id,
            who.name,
            every_days=body.every_days,
            folder=body.folder,
        )

    @app.get("/api/rechecks/{recheck_id}")
    def one_series(recheck_id: str, _: Viewer) -> dict[str, Any]:
        return rechecks.one(store, recheck_id)

    @app.post("/api/rechecks/{recheck_id}/stop")
    def stop_series(recheck_id: str, who: Submitter) -> dict[str, Any]:
        return rechecks.stop(store, recheck_id, who.name)

    @app.post(
        "/api/rechecks/{recheck_id}/logs",
        status_code=202,
        dependencies=[known_fields("logs", "candidate", "recent", "batch")],
    )
    def new_log(
        recheck_id: str,
        logs: UploadFile,
        candidate: UploadFile,
        who: Submitter,
        batch: Annotated[str | None, Form(max_length=100)] = None,
        recent: UploadFile | None = None,
    ) -> dict[str, str]:
        """A new log, with the model's probabilities for it. `batch` is its name, such as a date."""
        project, policy, _ = rechecks.rules(store, recheck_id)

        def fill(folder: Path) -> Files:
            files = keep(folder, logs, candidate, recent)
            return files[0], files[1], policy, files[2]

        named = rechecks.Batch(recheck_id, batch or f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S}")
        return submit(fill, "api", project, who.name, named)

    @app.post("/api/rechecks/{recheck_id}/simulate", status_code=202)
    def simulate_log(recheck_id: str, body: Simulate, who: Submitter) -> dict[str, str]:
        project, policy, origin = rechecks.rules(store, recheck_id)
        if origin != "demo":
            raise Conflict("Only the re-checks of a demo take simulated logs")
        found = rechecks.one(store, recheck_id)
        number = 1 + max((c["look"] for c in found["checks"]), default=-1)

        def fill(folder: Path) -> Files:
            seed = 1000 + secrets.randbelow(10**6)
            aged = body.effect == "harmful"
            logs, candidate, _ = write_newer(found["name"], folder, seed, aged)
            return logs, candidate, policy, None

        named = rechecks.Batch(recheck_id, f"demo-{number + 1}-{secrets.token_hex(2)}")
        return submit(fill, "demo", project, who.name, named)

    @app.post("/api/check")
    def check(logs: UploadFile, policy: UploadFile, _: Submitter) -> dict[str, Any]:
        """What this log could prove. Nothing is recorded and no candidate slot is used."""
        text = policy.file.read(MAX_POLICY + 1)
        if len(text) > MAX_POLICY:
            raise HTTPException(413, "Policy file is too large")
        suffix = Path(logs.filename or "").suffix.lower()
        if suffix not in {".csv", ".parquet"}:
            raise ContractError("logs: use a .csv or .parquet file")
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Too many evaluations are waiting. Try again shortly.")
        try:
            with tempfile.TemporaryDirectory(
                dir=own_folder(), ignore_cleanup_errors=True
            ) as folder:
                path = Path(folder) / f"logs{suffix}"
                with path.open("wb") as out:
                    shutil.copyfileobj(logs.file, out, 1 << 20)
                try:
                    rules = parse_policy(text.decode("utf-8-sig"))
                except UnicodeDecodeError as exc:
                    raise ContractError("Policy must be UTF-8 text") from exc
                return check_log(path, rules)
        finally:
            slots.release()

    @contextmanager
    def received(files: list[UploadFile]) -> Iterator[tuple[Path, list[Path]]]:
        """The files on disk, in the order of their names, until the work is done."""
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Too many evaluations are waiting. Try again shortly.")
        folder, named = None, {}
        try:
            folder = Path(tempfile.mkdtemp(dir=own_folder()))
            for i, upload in enumerate(sorted(files, key=lambda f: f.filename or "")):
                given = upload.filename or ""
                ending = [s.lower() for s in Path(given).suffixes[-2:]]
                if ending[-1:] and ending[-1] not in PACKED:
                    ending = ending[-1:]
                if not ending or any(s not in FORMATS and s not in PACKED for s in ending):
                    raise ContractError(
                        f"{given[:100] or 'This file'}: use CSV, TSV, JSON lines, Parquet or "
                        "SQLite, with the usual file ending"
                    )
                path = folder / f"in-{i:03d}{''.join(ending)}"  # never the client's file name
                named[path.name] = given[:100]
                with path.open("wb") as out:
                    shutil.copyfileobj(upload.file, out, 1 << 20)
            yield folder, [folder / name for name in named]
        except ContractError as exc:
            message = str(exc)
            for ours, theirs in named.items():
                message = message.replace(ours, theirs)
            if folder:
                shutil.rmtree(folder, ignore_errors=True)
            raise ContractError(message) from exc
        except BaseException:
            if folder:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        finally:
            slots.release()

    def reading(how: HowToRead) -> Reading:
        # Unpacked text is several times larger than its archive, but not a thousand times.
        return Reading(how.encoding, how.table, how.skip_bad, views=False, limit=4 * max_upload)

    @app.post("/api/import/inspect", dependencies=[known_fields("files", "how")])
    def inspect_log(
        files: Many, _: Submitter, how: Annotated[str, Form()] = "{}"
    ) -> dict[str, Any]:
        """What a log in any readable format holds. Unreadable lines are counted. Keeps nothing."""
        wanted = told(HowToRead, how)
        with received(files) as (folder, paths):
            found = inspect(paths, replace(reading(wanted), skip_bad=True))
            shutil.rmtree(folder, ignore_errors=True)
            return found

    @app.post(
        "/api/import", response_class=FileResponse, dependencies=[known_fields("files", "how")]
    )
    def import_log(files: Many, _: Submitter, how: Annotated[str, Form()] = "{}") -> Passing:
        """The same log as one clean CSV file. Keeps nothing."""
        wanted = told(HowToImport, how)
        recipe = Recipe(
            wanted.rename, wanted.probabilities, wanted.yes_no, wanted.one_hot, drop=wanted.drop
        )
        with received(files) as (folder, paths):
            convert(paths, folder / "clean.csv", recipe, how=reading(wanted), sort=wanted.sort)
            return Passing(folder / "clean.csv", folder)

    @app.post(
        "/api/import/align",
        response_class=FileResponse,
        dependencies=[known_fields("logs", "candidate", "column")],
    )
    def align_files(
        logs: UploadFile,
        candidate: UploadFile,
        _: Submitter,
        column: Annotated[str, Form()] = "decision_id",
    ) -> Passing:
        """The candidate file in the order of the log. A missing decision is an error."""
        with received([logs]) as (one, (log_path,)), received([candidate]) as (folder, (path,)):
            made = align(log_path, path, folder / "clean.csv", column)
            shutil.rmtree(one, ignore_errors=True)
            return Passing(folder / "clean.csv", folder, made.extra)

    @app.post("/api/demo/{scenario}", status_code=202)
    def demo(
        scenario: str,
        who: Submitter,
        project: Annotated[str, Query(max_length=63)] = "default",
    ) -> dict[str, str]:
        if scenario not in SCENARIOS:
            raise HTTPException(404, "No such demo")

        def fill(folder: Path) -> Files:
            logs, candidate, policy = write_demo(scenario, folder)
            return logs, candidate, policy.read_text(encoding="utf-8"), None

        # "demo" is set only here, and only demo rollouts accept simulated traffic.
        return submit(fill, "demo", project, who.name)

    @app.get("/api/rollouts")
    def rollouts(
        _: Viewer,
        project: Annotated[str | None, Query(max_length=63)] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
        offset: Annotated[int, Query(ge=0, le=10**9)] = 0,
        state: Literal["running", "rolled_back", "completed", "aborted"] | None = None,
    ) -> list[dict[str, Any]]:
        return service.list_rollouts(store, project, limit, offset, state)

    @app.post("/api/rollouts", status_code=201)
    def start(body: NewRollout, who: Submitter) -> dict[str, Any]:
        return service.start_rollout(store, body.evaluation_id, body.plan, who.name)

    @app.get("/api/rollouts/{rollout_id}")
    def rollout(rollout_id: str, _: Viewer) -> dict[str, Any]:
        return service.rollout_view(store, rollout_id)

    @app.post("/api/rollouts/{rollout_id}/observations")
    def observe(rollout_id: str, body: Observation, who: Submitter) -> dict[str, Any]:
        return service.observe(
            store,
            rollout_id,
            body.key,
            body.candidate.model_dump(),
            body.control.model_dump(),
            who.name,
            body.stage,
        )

    @app.post("/api/rollouts/{rollout_id}/advance")
    def advance(rollout_id: str, who: Submitter) -> dict[str, Any]:
        return service.advance(store, rollout_id, who.name)

    @app.post("/api/rollouts/{rollout_id}/abort")
    def abort(rollout_id: str, body: Abort, who: Submitter) -> dict[str, Any]:
        return service.abort(store, rollout_id, body.reason, who.name)

    @app.post("/api/rollouts/{rollout_id}/end-watch")
    def end_watch(rollout_id: str, who: Submitter) -> dict[str, Any]:
        """The users who kept the old model get the new one too. This cannot be undone."""
        return service.end_watch(store, rollout_id, who.name)

    @app.post("/api/rollouts/{rollout_id}/routers")
    def report(rollout_id: str, body: RouterReport, who: RouterRole) -> dict[str, Any]:
        """A router says what it did, and is told what to do. Repeating a report is harmless."""
        given = following.Report(**body.model_dump())
        return service.report_router(store, rollout_id, given, who.name)

    @app.post("/api/rollouts/{rollout_id}/router-checked")
    def router_checked(rollout_id: str, who: Submitter) -> dict[str, Any]:
        return service.router_checked(store, rollout_id, who.name)

    @app.post("/api/rollouts/{rollout_id}/simulate")
    def simulate(rollout_id: str, body: Simulate, who: Submitter) -> dict[str, Any]:
        return service.simulate_traffic(store, rollout_id, body.effect, who.name)

    async def flag_answer(
        request: Request, key: str | None, find: Callable[[Any], tuple[dict[str, Any], str | None]]
    ) -> Response:
        try:
            try:
                asked = json.loads(await request.body())
            except (ValueError, RecursionError):
                raise flags.Refused(400, "PARSE_ERROR", "The request is not JSON") from None
            found, tag = await asyncio.to_thread(find, asked)
        except flags.Refused as exc:
            return JSONResponse(exc.body(key), exc.status)
        headers = {"ETag": f'"{tag}"'} if tag else {}
        if tag and tag in request.headers.get("if-none-match", ""):
            return Response(status_code=304, headers=headers)
        return JSONResponse(found, headers=headers)

    @app.post("/ofrep/v1/evaluate/flags/{key}")
    async def flag(key: str, request: Request, _: Viewer) -> Response:
        """OpenFeature: whether a user meets the new model of the rollout with this id."""
        return await flag_answer(request, key, lambda asked: (flags.one(store, key, asked), None))

    @app.post("/ofrep/v1/evaluate/flags")
    async def every_flag(request: Request, _: Viewer) -> Response:
        """OpenFeature: the same for every rollout at once."""
        return await flag_answer(request, None, lambda asked: flags.every(store, asked))

    @app.get("/api/keys")
    def keys(_: Admin) -> list[dict[str, Any]]:
        return store.list_keys()

    @app.post("/api/keys", status_code=201)
    def new_key(body: NewKey, who: Admin) -> dict[str, str | None]:
        return create_key(store, body.name, body.role, who.name, body.kind)

    @app.post("/api/keys/{key_id}/kind")
    def key_kind(key_id: str, body: KeyKind, who: Admin) -> dict[str, str]:
        """Say whether a key from before version 2.10 belongs to a person or a program."""
        store.set_kind(key_id, body.kind, who.name)
        return {"id": key_id, "kind": body.kind}

    @app.delete("/api/keys/{key_id}")
    def revoke(key_id: str, who: Admin) -> dict[str, str]:
        store.revoke_key(key_id, who.name, bootstrap=bool(token))
        return {"id": key_id, "status": "revoked"}

    # Sign-in through a company account. These pages are for people who are not signed in yet.

    @app.get("/auth/options")
    def sign_in_options() -> dict[str, str | None]:
        """How people can sign in besides a key."""
        return {"account": sso.label if sso else None}

    def provider() -> Provider:
        if sso is None:
            raise HTTPException(404, "Sign-in through a company account is not set up")
        return sso

    def not_signed_in(reason: str) -> HTMLResponse:
        return HTMLResponse(
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>Not signed in</title>'
            '<link rel="stylesheet" href="/static/app.css"><main><h1>You are not signed in</h1>'
            f'<p>{html.escape(reason)}</p><p><a href="/">Back to Hindsight</a></p></main></html>',
            403,
        )

    @app.get("/auth/login", include_in_schema=False, response_model=None)
    def login(
        request: Request, then: Annotated[str, Query(max_length=500, alias="next")] = ""
    ) -> Response:
        company = provider()
        if request.url.hostname != company.host:  # the cookie below must reach the way back
            return RedirectResponse(f"{company.url}/auth/login?next={quote(then)}", 303)
        try:
            started = company.begin(then if then.startswith("#/") else "")
        except SignInFailed as exc:
            return not_signed_in(str(exc))
        answer = RedirectResponse(started.address, 303)
        # Lax, because the way back starts at another site.
        answer.set_cookie(
            cookie_name(SIGNING_IN, company),
            started.cookie,
            max_age=STATE_SECONDS,
            secure=company.secure,
            httponly=True,
            samesite="lax",
        )
        return answer

    @app.get("/auth/callback", include_in_schema=False, response_model=None)
    def signed_in(request: Request) -> Response:
        company = provider()
        kept = cookie_of(request.headers.get("cookie"), SIGNING_IN, company)
        answer: Response
        try:
            who, then = company.finish(kept, dict(request.query_params))
            secret = people.sign_in(store, who, company.hours)
        except (SignInFailed, ContractError) as exc:
            answer = not_signed_in(str(exc))
        else:
            answer = RedirectResponse(f"/{quote(then, safe='#/?&=%')}", 303)
            answer.set_cookie(
                cookie_name(SESSION, company),
                secret,
                max_age=int(company.hours * 3600),
                secure=company.secure,
                httponly=True,
                samesite="strict",
            )
        answer.delete_cookie(
            cookie_name(SIGNING_IN, company), secure=company.secure, httponly=True, samesite="lax"
        )
        return answer

    @app.delete("/api/session", status_code=204)
    def end_session(who: Viewer) -> Response:
        """Sign out of Hindsight. The company account stays signed in elsewhere."""
        if who.session is None:
            raise Conflict("You are not signed in with a company account")
        people.sign_out(store, who.session, who.name)
        answer = Response(status_code=204)
        if sso:
            answer.delete_cookie(
                cookie_name(SESSION, sso), secure=sso.secure, httponly=True, samesite="strict"
            )
        return answer

    @app.get("/api/people")
    def everyone(_: Admin) -> list[dict[str, Any]]:
        """Who has signed in through a company account."""
        return people.listed(store)

    @app.post("/api/people/{person}/block")
    def block(person: str, who: Admin) -> dict[str, str]:
        """End every session of this person, and refuse new ones."""
        people.set_blocked(store, person, True, who.name)
        return {"id": person, "status": "blocked"}

    @app.post("/api/people/{person}/allow")
    def allow(person: str, who: Admin) -> dict[str, str]:
        people.set_blocked(store, person, False, who.name)
        return {"id": person, "status": "allowed"}

    @app.get("/api/alerts")
    def alert_status(_: Admin) -> dict[str, Any]:
        return alerts.status() if alerts else {"configured": False}

    @app.post("/api/alerts/test")
    def alert_test(_: Admin) -> dict[str, Any]:
        if not alerts:
            raise Conflict("Alerts are off. Set HINDSIGHT_WEBHOOK_URL and restart the server.")
        alerts.send_test()
        return alerts.status()

    @app.get("/api/audit")
    def audit(
        _: Viewer,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        before: Annotated[int | None, Query(ge=0, le=2**62)] = None,
    ) -> list[dict[str, Any]]:
        return store.events(limit, before)

    @app.get("/api/audit/verify")
    def verify(_: Viewer, max_age: Annotated[float, Query(ge=0, le=3600)] = 0) -> dict[str, Any]:
        return store.verify(max_age)

    def build() -> str:
        """Changes whenever a file of the interface does. Part of every address, so a browser can
        keep the files without asking again and still never mixes two versions."""
        seen = [(p.name, (s := p.stat()).st_mtime_ns, s.st_size) for p in sorted(STATIC.iterdir())]
        return "v" + hashlib.sha256(repr((__version__, seen)).encode()).hexdigest()[:16]

    def asset(name: str, known: str | None, keep: bool = False) -> Response:
        path = STATIC / name
        media = MIME.get(path.suffix.lower())
        # One plain file name from one directory: no separators, drive letters or links out.
        if (
            not STATIC_NAME.fullmatch(name)
            or media is None
            or not path.is_file()
            or path.resolve().parent != STATIC.resolve()
        ):
            raise HTTPException(404, "No such file")
        content = path.read_bytes()
        if name == "index.html":
            content = content.replace(b'"/static/', f'"/static/{build()}/'.encode())
        # The browser keeps its copy but asks each time, so an upgrade shows at once.
        tag = f'"{hashlib.sha256(content).hexdigest()[:32]}"'
        lasting = "public, max-age=31536000, immutable"
        headers = {"ETag": tag, "Cache-Control": lasting if keep else "no-cache"}
        if known and tag in (t.strip().removeprefix("W/") for t in known.split(",")):
            return Response(status_code=304, headers=headers)
        return Response(content, media_type=media, headers=headers)

    @app.get("/static/{name}", include_in_schema=False, response_model=None)
    def static(name: str, if_none_match: Annotated[str | None, Header()] = None) -> Response:
        return asset(name, if_none_match)

    @app.get("/static/{version}/{name}", include_in_schema=False, response_model=None)
    def versioned(
        version: str, name: str, if_none_match: Annotated[str | None, Header()] = None
    ) -> Response:
        # An older address gets today's file, which must then not be kept under that address.
        return asset(name, if_none_match, keep=version == build())

    @app.get("/", include_in_schema=False, response_model=None)
    def index(if_none_match: Annotated[str | None, Header()] = None) -> Response:
        return asset("index.html", if_none_match)

    return app
