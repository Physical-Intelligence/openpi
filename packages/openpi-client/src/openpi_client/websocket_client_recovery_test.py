from concurrent.futures import Future
import threading
from unittest import mock

import numpy as np
import pytest

from openpi_client import msgpack_numpy
from openpi_client import websocket_client_policy


def _call_with_timeout(func, *args, **kwargs):
    result = Future()

    def run():
        try:
            result.set_result(func(*args, **kwargs))
        except Exception as exc:
            result.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return result.result(timeout=5)


def test_connection_refused_retries_and_reads_metadata(monkeypatch):
    connection = mock.Mock()
    metadata = {"policy": "test"}
    connection.recv.side_effect = [msgpack_numpy.packb(metadata)]
    connect = mock.Mock(side_effect=[ConnectionRefusedError(), connection])
    monkeypatch.setattr(websocket_client_policy.websockets.sync.client, "connect", connect)
    clock = mock.Mock()
    monkeypatch.setattr(websocket_client_policy, "time", clock)

    client = _call_with_timeout(websocket_client_policy.WebsocketClientPolicy, host="localhost")

    clock.sleep.assert_called_once()
    assert clock.sleep.call_args[0][0] > 0
    assert _call_with_timeout(client.get_server_metadata) == metadata


def test_infer_recovers_after_observation_packing_error(monkeypatch):
    connection = mock.Mock()
    reply = {"actions": [[1.0, 2.0]]}
    connection.recv.side_effect = [msgpack_numpy.packb({}), msgpack_numpy.packb(reply)]
    connect = mock.Mock(side_effect=[connection])
    monkeypatch.setattr(websocket_client_policy.websockets.sync.client, "connect", connect)
    client = _call_with_timeout(websocket_client_policy.WebsocketClientPolicy, host="localhost")

    with pytest.raises(ValueError, match="Unsupported dtype"):
        _call_with_timeout(client.infer, {"prompt": "first", "state": np.array([1], dtype=object)})
    connection.send.assert_not_called()
    connection.recv.assert_called_once_with()

    state = np.array([2], dtype=np.float32)
    assert _call_with_timeout(client.infer, {"prompt": "second", "state": state}) == reply
    connection.send.assert_called_once()
    sent = msgpack_numpy.unpackb(connection.send.call_args[0][0])
    assert sent["prompt"] == "second"
    np.testing.assert_array_equal(sent["state"], state)
