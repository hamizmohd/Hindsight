"""A small web server in front of two models, which sends every request to one of them.

For services that cannot use the Python router. Requests and answers are passed on as they come,
in pieces, so that long uploads and streamed answers work. Where another proxy carries the traffic,
`Decider` only tells it which model to use.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterable

from starlette.types import Message, Receive, Scope, Send

from .errors import ContractError
from .router import Route, Router
from .sdk import Arm
from .upstream import Answer, Broken, Client, Headers, Origin, Unreachable, origin

log = logging.getLogger("hindsight")

ARM_HEADER = "x-hindsight-arm"
COUNTS_HEADER = "x-hindsight-counts"
HEALTH = "/_hindsight/healthz"
# The settings for nginx use these two, which older settings and other proxies do not. So Hindsight
# knows whether it would hear of a fallback, and never takes silence for "none".
WATCHED = "/_hindsight/arm-and-fallbacks"
FALLBACK = "/_hindsight/fallback"
# nginx only tells of fallbacks. If it has not after this many seconds, the new model was reached.
# Its settings allow 2 seconds to connect.
SILENCE = 10.0
# These describe one connection, not the request, so they end here.
HOP = {
    b"connection",
    b"expect",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"proxy-connection",
    b"te",
    b"trailer",
    b"transfer-encoding",
    b"upgrade",
}


def _passed_on(headers: Iterable[tuple[bytes, bytes]]) -> Headers:
    kept = [(k.lower(), v) for k, v in headers]
    named = {n.strip().lower() for k, v in kept if k == b"connection" for n in v.split(b",")}
    chunked = any(k == b"transfer-encoding" for k, _ in kept)
    # With both lengths given, two servers could disagree on where the request ends.
    drop = HOP | named | ({b"content-length"} if chunked else set())
    return [(k, v) for k, v in kept if k not in drop]


class Decider:
    """An ASGI application that says which model a request belongs to, for a proxy that asks.

    The unit, normally a user, is read from one header or cookie. Any path will do, because some
    proxies ask with the path of the visitor's request.
    """

    def __init__(self, router: Router, *, header: str | None = None, cookie: str | None = None):
        if bool(header) == bool(cookie):
            raise ContractError("Name either the header or the cookie that identifies a user")
        self.router = router
        self.header = header.lower().encode("latin-1", "replace") if header else None
        self.cookie = cookie

    def unit(self, headers: Iterable[tuple[bytes, bytes]]) -> str | None:
        """Exactly one value, or nobody: two could be an attempt to choose the model."""
        if self.header:
            found = [v for k, v in headers if k.lower() == self.header]
        else:
            wanted = str(self.cookie).encode("latin-1", "replace")
            pairs = (p.partition(b"=") for k, v in headers if k == b"cookie" for p in v.split(b";"))
            found = [value for name, _, value in pairs if name.strip() == wanted]
        if len(found) != 1:
            return None
        return found[0].strip().decode("utf-8", "backslashreplace") or None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
        elif scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1003})
        elif scope["method"] == "CONNECT":
            await _answer(send, 405, {"detail": "This is not an open proxy"})
        elif scope["path"] == HEALTH:
            following = self.router.state != "unknown"
            await _answer(send, 200, {"status": "ok", "following": following})
        else:
            await self._handle(scope, receive, send)

    async def _handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["path"] == FALLBACK:
            self.router.fell_back()
            await _answer(send, 200, {"noted": True})
            return
        watched = scope["path"] == WATCHED
        within = SILENCE if watched else None
        route = self.router.route(self.unit(scope["headers"]), watched=watched, within=within)
        counts = b"yes" if route.counts else b"no"
        said = [(ARM_HEADER.encode(), route.arm.encode()), (COUNTS_HEADER.encode(), counts)]
        await _answer(send, 200, {"arm": route.arm, "counts": route.counts}, said)

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        while (await receive())["type"] != "lifespan.shutdown":
            await send({"type": "lifespan.startup.complete"})
        await asyncio.to_thread(self.router.close)
        self._close()
        await send({"type": "lifespan.shutdown.complete"})

    def _close(self) -> None:
        pass


class Proxy(Decider):
    """An ASGI application that passes every request on to its model."""

    def __init__(
        self,
        router: Router,
        *,
        control: str,
        candidate: str,
        header: str | None = None,
        cookie: str | None = None,
        timeout: float = 300.0,
    ):
        super().__init__(router, header=header, cookie=cookie)
        self.targets: dict[Arm, Origin] = {
            "control": origin(control, "control"),
            "candidate": origin(candidate, "candidate"),
        }
        if not timeout > 0:
            raise ContractError("timeout must be above 0")
        self.client = Client(timeout)

    def _close(self) -> None:
        self.client.close()

    async def _handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        route = self.router.route(self.unit(scope["headers"]), watched=True)
        headers = [
            (k, v)
            for k, v in _passed_on(scope["headers"])
            # Nobody may claim an arm. Some frameworks read an underscore as a dash.
            if k != b"host" and k.replace(b"_", b"-") != ARM_HEADER.encode()
        ]
        given = {k.lower(): v for k, v in scope["headers"]}
        if b"transfer-encoding" in given:
            headers.append((b"transfer-encoding", b"chunked"))
        if b"x-forwarded-host" not in given:
            headers.append((b"x-forwarded-host", given.get(b"host", b"")))
        headers = _forwarded(headers, scope)
        if route.counts:
            headers.append((ARM_HEADER.encode(), route.arm.encode()))
        body = _Body(receive, any(k in given for k in (b"content-length", b"transfer-encoding")))
        started = False

        async def passing(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        work = asyncio.create_task(self._exchange(scope, route, headers, body, passing))
        leaving = asyncio.create_task(body.left())
        try:
            await asyncio.wait({work, leaving}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                return  # nobody waits for this answer, so the model may stop writing it
            await work
        except TimeoutError:
            if started:
                raise
            await _answer(send, 504, {"detail": "The model did not answer in time"})
        except (Unreachable, Broken) as exc:
            if started:
                raise  # half an answer must not look complete
            log.warning("Hindsight router: %s failed (%s)", route.arm, exc)
            await _answer(send, 502, {"detail": "The model could not be reached"})
        finally:
            for task in (work, leaving):
                task.cancel()
            await asyncio.gather(work, leaving, return_exceptions=True)

    async def _exchange(
        self, scope: Scope, route: Route, headers: Headers, body: _Body, send: Send
    ) -> None:
        if route.arm == "control":
            answer = await self._ask(scope, "control", headers, body)
        else:
            try:
                answer = await self._ask_new(scope, route, headers, body)
            except Unreachable as exc:
                # Nothing was sent yet, so asking the other model cannot do anything twice.
                log.warning("Hindsight router: the new model is down (%s)", exc)
                answer = await self._ask(scope, "control", headers, body)
        try:
            raw = _passed_on(answer.headers)
            await send({"type": "http.response.start", "status": answer.status, "headers": raw})
            async for piece in answer:
                await send({"type": "http.response.body", "body": piece, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            await answer.close()

    async def _ask_new(self, scope: Scope, route: Route, headers: Headers, body: _Body) -> Answer:
        """Ask the new model, and tell the router as soon as it is known whether it was reached."""
        trying = told = False

        def tell(reached: bool) -> None:
            nonlocal told
            if not told:
                told = True
                self.router.settled(route, reached)

        def opening(now: bool) -> None:
            nonlocal trying
            trying = now
            if not now:
                tell(True)

        try:
            return await self._ask(scope, "candidate", headers, body, opening)
        finally:
            # A visitor who left while the connection was still being tried did not reach it either.
            tell(not trying)

    async def _ask(
        self,
        scope: Scope,
        arm: Arm,
        headers: Headers,
        body: _Body,
        opening: Callable[[bool], None] = lambda _: None,
    ) -> Answer:
        path: bytes = scope.get("raw_path") or scope["path"].encode("ascii", "replace")
        if query := scope["query_string"]:
            path += b"?" + query  # as it came, never spelt anew
        pieces = body.pieces() if body.expected else None
        target = self.targets[arm]
        return await self.client.ask(target, scope["method"], path, headers, pieces, opening)


class _Body:
    """The request body in pieces, and afterwards the news that the visitor left."""

    def __init__(self, receive: Receive, expected: bool):
        self.receive, self.expected = receive, expected
        self.read, self.gone = asyncio.Event(), False
        if not expected:
            self.read.set()

    async def pieces(self) -> AsyncIterator[bytes]:
        more = not self.read.is_set()
        while more:
            message = await self.receive()
            if message["type"] == "http.disconnect":
                self.gone = True
                break
            if piece := message.get("body", b""):
                yield piece
            more = message.get("more_body", False)
        self.read.set()
        if self.gone:  # an unfinished request must not look finished; `left` ends it
            await asyncio.Event().wait()

    async def left(self) -> None:
        await self.read.wait()
        while not self.gone and (await self.receive())["type"] != "http.disconnect":
            pass


def _forwarded(headers: Headers, scope: Scope) -> Headers:
    """Add who asked. Earlier proxies come first in the list, as usual."""
    client = scope.get("client")
    came = [v for k, v in headers if k == b"x-forwarded-for"]
    came += [client[0].encode()] if client else []
    kept = [(k, v) for k, v in headers if k != b"x-forwarded-for"]
    if not any(k == b"x-forwarded-proto" for k, _ in kept):
        kept.append((b"x-forwarded-proto", scope["scheme"].encode()))
    return [*kept, (b"x-forwarded-for", b", ".join(came))]


async def _answer(
    send: Send, status: int, content: dict[str, object], more: Headers | None = None
) -> None:
    body = json.dumps(content).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        (b"cache-control", b"no-store"),
        *(more or []),
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})
