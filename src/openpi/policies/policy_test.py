from unittest import mock

import numpy as np
from openpi_client import action_chunk_broker
import pytest
import torch

from openpi.policies import aloha_policy
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config


def test_batch_preserves_observation_order():
    batch_sizes = []

    class StateModel(torch.nn.Module):
        def sample_actions(self, device, observation, *, noise):
            batch_sizes.append(observation.state.shape[0])
            return observation.state[:, None, :] + noise

    def prepare(obs):
        value = obs.pop("value")
        return {"image": {}, "image_mask": {}, "state": np.array([value], dtype=np.float32)}

    policy = _policy.Policy(StateModel(), is_pytorch=True, transforms=[prepare])
    observations = [{"value": 4}, {"value": 9}]
    noise = np.array([[[1]], [[3]]], dtype=np.float32)
    results = policy.infer_batch(observations, noise=noise)
    assert batch_sizes == [2]
    np.testing.assert_array_equal([r["actions"] for r in results], [[[5]], [[12]]])
    np.testing.assert_array_equal(policy.infer(observations[0], noise=noise[0])["actions"], results[0]["actions"])
    assert observations == [{"value": 4}, {"value": 9}]
    with pytest.raises(ValueError, match="at least one observation"):
        policy.infer_batch([])


def test_batch_rejects_mixed_image_dtypes():
    policy = _policy.Policy(mock.Mock(), is_pytorch=True)
    image = np.full((2, 2, 3), 255, dtype=np.uint8)
    obs = {"image": {"front": image}, "image_mask": {"front": True}, "state": np.zeros(1, dtype=np.float32)}
    normalized = {**obs, "image": {"front": np.ones_like(image, dtype=np.float32)}}

    with pytest.raises(ValueError, match="dtype.*front"):
        policy.infer_batch([obs, normalized])


@pytest.mark.manual
def test_infer():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    example = aloha_policy.make_aloha_example()
    result = policy.infer(example)

    assert result["actions"].shape == (config.model.action_horizon, 14)


@pytest.mark.manual
def test_broker():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # Only execute the first half of the chunk.
        action_horizon=config.model.action_horizon // 2,
    )

    example = aloha_policy.make_aloha_example()
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        assert outputs["actions"].shape == (14,)
