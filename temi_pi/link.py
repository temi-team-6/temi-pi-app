from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

log = logging.getLogger("link")

PING_INTERVAL_S = 25.0
RECONNECT_DELAYS_S = (1.0, 2.0, 4.0, 5.0)
OUTBOX_LIMIT = 20
RESENT_TYPES = frozenset({"trial.completed"})

Handler = Callable[[dict[str, Any]], Awaitable[None]]


def envelope(type_: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"type": type_, "id": uuid4().hex, "ts": datetime.now(UTC).isoformat(), "payload": payload or {}}


class DeviceLink:
    def __init__(self, url: str, on_message: Handler) -> None:
        self._url = url
        self._on_message = on_message
        self._ws: websockets.ClientConnection | None = None
        self._outbox: deque[dict[str, Any]] = deque(maxlen=OUTBOX_LIMIT)
        self.connected = asyncio.Event()

    async def send(self, type_: str, payload: dict[str, Any] | None = None) -> None:
        message = envelope(type_, payload)
        ws = self._ws
        if ws is not None:
            try:
                await ws.send(json.dumps(message))
                log.info("-> %s %s", type_, payload or {})
                return
            except ConnectionClosed:
                pass
        if type_ in RESENT_TYPES:
            self._outbox.append(message)
            log.warning("offline, queued %s for resend", type_)
        else:
            log.warning("offline, dropped %s", type_)

    async def run(self) -> None:
        attempt = 0
        while True:
            try:
                async with websockets.connect(self._url, open_timeout=10, ping_interval=None,
                                              max_size=2**20) as ws:
                    attempt = 0
                    self._ws = ws
                    self.connected.set()
                    await self._flush(ws)
                    pinger = asyncio.create_task(self._ping(ws))
                    try:
                        async for raw in ws:
                            await self._dispatch(raw)
                    finally:
                        pinger.cancel()
                log.warning("server closed the connection (code %s)", ws.close_code)
            except InvalidStatus as e:
                log.error("handshake rejected: HTTP %s (check PI_TOKEN)", e.response.status_code)
            except (OSError, TimeoutError, WebSocketException) as e:
                log.warning("connection failed: %s", e)
            finally:
                self._ws = None
                self.connected.clear()
            delay = RECONNECT_DELAYS_S[min(attempt, len(RECONNECT_DELAYS_S) - 1)]
            attempt += 1
            await asyncio.sleep(delay)

    async def _flush(self, ws: websockets.ClientConnection) -> None:
        while self._outbox:
            message = self._outbox.popleft()
            await ws.send(json.dumps(message))
            log.info("-> (resent) %s", message["type"])

    async def _ping(self, ws: websockets.ClientConnection) -> None:
        while True:
            await asyncio.sleep(PING_INTERVAL_S)
            await ws.send(json.dumps(envelope("ping")))

    async def _dispatch(self, raw: str | bytes) -> None:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("ignored non-JSON frame")
            return
        kind = message.get("type")
        if kind == "pong":
            return
        if kind == "error":
            log.error("server error: %s", message.get("payload"))
            return
        log.info("<- %s %s", kind, message.get("payload"))
        try:
            await self._on_message(message)
        except Exception:
            log.exception("handler failed for %s", kind)
