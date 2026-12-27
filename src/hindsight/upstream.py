"""HTTP requests from the forwarding server to a model. The protocol itself is left to h11.

General HTTP clients follow redirects, unpack answers and keep cookies. A server in between must
do none of that, and must know exactly whether a failed request can have reached the model.
"""

from __future__ import annotations

import asyncio
import ssl
import time
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass
from urllib.parse import urlsplit

import h11

from .errors import ContractError

Headers = list[tuple[bytes, bytes]]

CONNECT = 2.0  # seconds to reach a model
IDLE = 2.0  # seconds a connection is kept; usual servers close theirs after 5 or more
KEPT = 100  # idle connections per model
PIECE = 1 << 16
MAX_HEAD = 1 << 17  # bytes of all headers of an answer


class Unreachable(Exception):
    """No connection, so the model cannot have seen the request."""


class Broken(Exception):
    """The connection failed later, so the model may have acted on the request."""


@dataclass(frozen=True)
class Origin:
    host: str
    port: int
    tls: bool
    name: bytes  # for the Host header


def origin(url: str, what: str) -> Origin:
    try:
        parts = urlsplit(url)
        port = parts.port
        name = parts.netloc.encode("ascii")
    except ValueError as exc:
        raise ContractError(f"{what} is not a valid address") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        raise ContractError(f"{what} must look like http://host[:port]")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ContractError(f"{what} must have no path. Requests keep the path they came with")
    tls = parts.scheme == "https"
    return Origin(parts.hostname, port or (443 if tls else 80), tls, name)


class _Link:
    """One connection. It carries one request at a time."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader, self.writer = reader, writer
        self.state = h11.Connection(h11.CLIENT, max_incomplete_event_size=MAX_HEAD)
        self.since = 0.0

    def usable(self) -> bool:
        fresh = time.monotonic() - self.since < IDLE
        return fresh and not self.reader.at_eof() and not self.writer.is_closing()

    def close(self) -> None:
        with suppress(Exception):
            self.writer.close()


class Answer:
    """The start of an answer. Iterate for the body, and always close it."""

    def __init__(self, client: Client, target: Origin, link: _Link, timeout: float):
        self._client, self._target, self._link, self._timeout = client, target, link, timeout
        self._limit: asyncio.Timeout | None = None
        self._sender: asyncio.Task[None] | None = None
        self.status = 0
        self.headers: Headers = []

    async def _send(self, head: h11.Request, body: AsyncIterator[bytes] | None) -> None:
        state, writer = self._link.state, self._link.writer
        start = state.send(head) or b""
        if body is None:  # one packet
            writer.write(start + (state.send(h11.EndOfMessage()) or b""))
            await writer.drain()
            return
        writer.write(start)
        async for piece in body:
            writer.write(state.send(h11.Data(data=piece)) or b"")
            await writer.drain()
            if self._limit:  # a slow upload is not a silent model
                self._limit.reschedule(asyncio.get_running_loop().time() + self._timeout)
        writer.write(state.send(h11.EndOfMessage()) or b"")
        await writer.drain()

    async def start(self, head: h11.Request, body: AsyncIterator[bytes] | None) -> None:
        # Side by side, because a model may answer before it has read everything.
        self._sender = asyncio.create_task(self._send(head, body))
        while True:
            event = await self._next()
            if isinstance(event, h11.Response):
                self.status, self.headers = event.status_code, list(event.headers)
                return

    async def _next(self) -> h11.Event:
        while True:
            try:
                event = self._link.state.next_event()
                if event is h11.NEED_DATA:
                    async with asyncio.timeout(self._timeout) as self._limit:
                        data = await self._link.reader.read(PIECE)
                    self._limit = None
                    self._link.state.receive_data(data)
                    continue
            except (OSError, h11.RemoteProtocolError) as exc:
                if isinstance(exc, TimeoutError):
                    raise
                raise Broken(type(exc).__name__) from exc
            if isinstance(event, h11.ConnectionClosed) or event is h11.PAUSED:
                raise Broken("the connection closed")
            assert not isinstance(event, type)  # noqa: S101 - both signals are handled above
            return event

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            event = await self._next()
            if isinstance(event, h11.Data):
                yield bytes(event.data)
            elif isinstance(event, h11.EndOfMessage):
                self._keep()
                return

    def _keep(self) -> None:
        state, sender = self._link.state, self._sender
        sent = sender is not None and sender.done() and not sender.cancelled()
        if sent and state.our_state is h11.DONE and state.their_state is h11.DONE:
            state.start_next_cycle()
            self._client.keep(self._target, self._link)
            self._sender = None

    async def close(self) -> None:
        if self._sender is None:
            return  # the connection went back
        self._sender.cancel()
        self._link.close()
        await asyncio.gather(self._sender, return_exceptions=True)
        self._sender = None


class Client:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self._idle: dict[Origin, list[_Link]] = {}
        self._tls: ssl.SSLContext | None = None

    def keep(self, target: Origin, link: _Link) -> None:
        link.since = time.monotonic()
        idle = self._idle.setdefault(target, [])
        while idle and (len(idle) >= KEPT or not idle[0].usable()):
            idle.pop(0).close()
        idle.append(link)

    def close(self) -> None:
        for links in self._idle.values():
            for link in links:
                link.close()
        self._idle.clear()

    async def _open(self, target: Origin) -> _Link:
        if target.tls and self._tls is None:
            self._tls = ssl.create_default_context()
        try:
            async with asyncio.timeout(CONNECT):
                return _Link(
                    *await asyncio.open_connection(
                        target.host, target.port, ssl=self._tls if target.tls else None
                    )
                )
        except (OSError, UnicodeError) as exc:  # also a timeout or a wrong certificate
            raise Unreachable(type(exc).__name__) from exc

    async def ask(
        self,
        target: Origin,
        method: str,
        path: bytes,
        headers: Headers,
        body: AsyncIterator[bytes] | None = None,
        opening: Callable[[bool], None] = lambda _: None,
    ) -> Answer:
        """`opening` hears True before a new connection is tried, and False once it stands."""

        async def new_link() -> _Link:
            opening(True)
            link = await self._open(target)
            opening(False)
            return link

        try:
            head = h11.Request(
                method=method, target=path, headers=[(b"host", target.name), *headers]
            )
        except h11.LocalProtocolError as exc:
            raise Broken("this request cannot be passed on") from exc
        idle = self._idle.get(target, [])
        while idle:
            link = idle.pop()
            if link.usable():
                break
            link.close()
        else:
            return await self._try(target, await new_link(), head, body)
        try:
            return await self._try(target, link, head, body)
        except Broken:
            # The model may have closed this kept connection just now. Reading twice is harmless.
            if body is not None or method not in ("GET", "HEAD", "OPTIONS"):
                raise
        return await self._try(target, await new_link(), head, None)

    async def _try(
        self, target: Origin, link: _Link, head: h11.Request, body: AsyncIterator[bytes] | None
    ) -> Answer:
        answer = Answer(self, target, link, self.timeout)
        try:
            await answer.start(head, body)
        except BaseException:
            await answer.close()
            raise
        return answer
