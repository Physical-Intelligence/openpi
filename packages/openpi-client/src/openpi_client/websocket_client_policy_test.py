import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

import numpy as np
import pytest
import websockets.asyncio.server
import websockets.exceptions

from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy


def _start_echo_server():
    """Starts a server that answers each request, in order and without request ids, with its own tag."""
    ready = []
    ready_event = threading.Event()

    async def handler(websocket):
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack({}))
        async for message in websocket:
            obs = msgpack_numpy.unpackb(message)
            await websocket.send(packer.pack({"actions": np.full((3, 2), obs["tag"], dtype=np.float32)}))

    async def serve():
        stop = asyncio.Event()
        async with websockets.asyncio.server.serve(handler, "127.0.0.1", 0, compression=None) as server:
            ready.extend([asyncio.get_running_loop(), stop, server.sockets[0].getsockname()[1]])
            ready_event.set()
            await stop.wait()

    thread = threading.Thread(target=lambda: asyncio.run(serve()), daemon=True)
    thread.start()
    assert ready_event.wait(timeout=5)
    loop, stop, port = ready
    return loop, stop, port, thread


def test_concurrent_infer_returns_each_callers_own_actions():
    loop, stop, port, thread = _start_echo_server()
    client = WebsocketClientPolicy("127.0.0.1", port)
    connection = client._ws
    original_send, original_recv = connection.send, connection.recv
    connection.recv = lambda: original_recv(timeout=5)

    # Hold the first caller after it has sent, before it reads its response, so that the second caller
    # runs in between. Without a lock around send and recv, the second caller reads the first one's
    # response.
    first_sent, release = threading.Event(), threading.Event()

    def gated_send(data):
        original_send(data)
        if not first_sent.is_set():
            first_sent.set()
            assert release.wait(timeout=10)

    connection.send = gated_send
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            a = executor.submit(client.infer, {"tag": 11})
            try:
                assert first_sent.wait(timeout=5)
                b = executor.submit(client.infer, {"tag": 22})
                try:
                    b.result(timeout=1)
                except FutureTimeoutError:
                    pass  # blocked behind the first call, as it should be
            finally:
                release.set()
            actual = (int(a.result(timeout=5)["actions"][0, 0]), int(b.result(timeout=5)["actions"][0, 0]))
        assert actual == (11, 22)
    finally:
        release.set()
        connection.close()
        loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=5)


def test_concurrent_infer_does_not_mix_observations_while_packing():
    loop, stop, port, thread = _start_echo_server()
    client = WebsocketClientPolicy("127.0.0.1", port)
    connection = client._ws
    original_recv = connection.recv
    connection.recv = lambda: original_recv(timeout=5)
    packing, release = threading.Event(), threading.Event()

    # Hold the first caller halfway through packing. The packer has one buffer, so without the lock the
    # second caller packs into the first one's observation.
    class GatedArray(np.ndarray):
        def tobytes(self, *args, **kwargs):
            packing.set()
            assert release.wait(timeout=10)
            return super().tobytes(*args, **kwargs)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            a = executor.submit(client.infer, {"tag": np.array(11).view(GatedArray)})
            try:
                assert packing.wait(timeout=5)
                b = executor.submit(client.infer, {"tag": np.array(22)})
                try:
                    b.result(timeout=1)
                except FutureTimeoutError:
                    pass  # blocked behind the first call, as it should be
            finally:
                release.set()
            actual = (int(a.result(timeout=5)["actions"][0, 0]), int(b.result(timeout=5)["actions"][0, 0]))
        assert actual == (11, 22)
    finally:
        release.set()
        connection.close()
        loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=5)


def test_interrupted_infer_does_not_leave_its_response_for_the_next_call():
    loop, stop, port, thread = _start_echo_server()
    client = WebsocketClientPolicy("127.0.0.1", port)
    connection = client._ws
    original_recv = connection.recv

    def interrupted_recv():
        connection.recv = lambda: original_recv(timeout=5)
        raise KeyboardInterrupt

    connection.recv = interrupted_recv
    try:
        with pytest.raises(KeyboardInterrupt):
            client.infer({"tag": 11})
        with pytest.raises(websockets.exceptions.ConnectionClosed):
            client.infer({"tag": 22})
    finally:
        connection.close()
        loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=5)
