import asyncio
import socket
import threading

import numpy as np
from openpi_client import websocket_client_policy

from openpi.serving import websocket_policy_server


class _Policy:
    def infer(self, obs: dict) -> dict:
        return {"actions": np.zeros((4, 2))}

    def reset(self) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(**kwargs) -> tuple[int, asyncio.AbstractEventLoop, asyncio.Task]:
    port = _free_port()
    server = websocket_policy_server.WebsocketPolicyServer(_Policy(), host="127.0.0.1", port=port, **kwargs)
    loop = asyncio.new_event_loop()
    task = loop.create_task(server.run())
    threading.Thread(target=lambda: loop.run_until_complete(asyncio.wait([task])), daemon=True).start()
    return port, loop, task


def test_model_identity_in_metadata_and_every_reply():
    port, loop, task = _serve(metadata={"name": "pi05"}, model_identity="sha256:abc")
    try:
        client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
        assert client.get_server_metadata() == {"name": "pi05", "model_identity": "sha256:abc"}
        reply = client.infer({"state": np.zeros(2)})
        assert reply["model_identity"] == "sha256:abc"
        assert reply["actions"].shape == (4, 2)
    finally:
        loop.call_soon_threadsafe(task.cancel)


def test_no_model_identity_by_default():
    port, loop, task = _serve(metadata={"name": "pi05"})
    try:
        client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
        assert client.get_server_metadata() == {"name": "pi05"}
        assert "model_identity" not in client.infer({"state": np.zeros(2)})
    finally:
        loop.call_soon_threadsafe(task.cancel)
