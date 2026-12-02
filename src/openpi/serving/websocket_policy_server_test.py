import asyncio
from unittest import mock

from openpi_client import base_policy
from openpi_client import websocket_client_policy
import pytest
import websockets.asyncio.server as ws

from openpi.serving import websocket_policy_server


def test_single_and_batch_requests():
    policy = mock.create_autospec(base_policy.BasePolicy, instance=True)
    policy.infer.side_effect = lambda obs: {"actions": obs["batch"]}
    policy.infer_batch.side_effect = lambda batch: [{"actions": obs["batch"]} for obs in batch]
    observations = [{"batch": 3}, {"batch": 7}]

    def check_requests(port):
        client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
        for invalid in (observations[0], [1]):
            with pytest.raises(TypeError, match="list of observation dictionaries"):
                client.infer_batch(invalid)
        with pytest.raises(ValueError, match="at least one observation"):
            client.infer_batch([])
        assert client.infer(observations[0])["actions"] == 3
        results = client.infer_batch(observations)
        assert [r["actions"] for r in results] == [3, 7]
        assert all("infer_ms" in r["server_timing"] for r in results)

    async def run():
        server = websocket_policy_server.WebsocketPolicyServer(policy)
        async with ws.serve(server._handler, "127.0.0.1", 0) as listener:  # noqa: SLF001
            await asyncio.to_thread(check_requests, listener.sockets[0].getsockname()[1])

    asyncio.run(run())
    policy.infer.assert_called_once_with(observations[0])
    policy.infer_batch.assert_called_once_with(observations)
