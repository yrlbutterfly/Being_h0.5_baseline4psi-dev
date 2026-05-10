from __future__ import annotations

import asyncio
import http
import logging
import time
import traceback
from typing import Any, Dict

import websockets
import websockets.asyncio.server as websocket_server
import websockets.frames

from . import msgpack_numpy


logger = logging.getLogger(__name__)


class EgoVLAWebsocketPolicyServer:
    """EgoVLA-style WebSocket inference server for a policy with infer(obs)."""

    def __init__(
        self,
        *,
        policy: Any,
        host: str = "0.0.0.0",
        port: int = 8765,
        metadata: Dict[str, Any] | None = None,
        log_obs_details: bool = False,
    ) -> None:
        self.policy = policy
        self.host = host
        self.port = port
        self.metadata = metadata or {}
        self.log_obs_details = log_obs_details

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        async with websocket_server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            logger.info("Serving EgoVLA-compatible Being-H policy on %s:%s", self.host, self.port)
            await server.serve_forever()

    async def _handler(self, websocket: websocket_server.ServerConnection) -> None:
        logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.metadata))

        while True:
            try:
                raw_obs = await websocket.recv()
                obs = msgpack_numpy.unpackb(raw_obs)
                if self.log_obs_details:
                    logger.info("Received observation keys: %s", list(obs.keys()))

                start = time.monotonic()
                action = self.policy.infer(obs)
                action["server_timing"] = {"infer_ms": (time.monotonic() - start) * 1000.0}
                await websocket.send(packer.pack(action))
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(
    connection: websocket_server.ServerConnection,
    request: websocket_server.Request,
) -> websocket_server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None
