import dataclasses

import pytest
import torch
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from openpi.models.pi0_config import Pi0Config
from openpi.models.pi0_config import RTCConfig
from openpi.models_pytorch import rtc
from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding
from openpi.training.config import get_config


@pytest.mark.parametrize("distribution", ["uniform", "exponential"])
def test_delays_cover_valid_range_and_favor_short_prefixes(distribution):
    torch.manual_seed(4)
    delays = rtc.sample_delays(20000, RTCConfig(max_delay=5, distribution=distribution), "cpu")
    counts = delays.bincount(minlength=5)
    assert delays.min() == 0
    assert delays.max() == 4
    assert (counts > 0).all()
    if distribution == "exponential":
        assert (counts[:-1] > counts[1:]).all()
    else:
        assert counts.max() < counts.min() * 1.2
    # Extreme temperatures must remain numerically stable.
    assert rtc.sample_delays(10, RTCConfig(temperature=1e-30), "cpu").eq(0).all()


def test_clean_prefixes_loss_normalization_and_gradients():
    actions = torch.randn(3, 5, 2)
    noise = torch.randn_like(actions)
    time = torch.tensor([0.2, 0.5, 0.8])
    delays = torch.tensor([0, 2, 4])
    times, mask = rtc.condition_time(time, delays, 5)
    noisy = times[..., None] * noise + (1 - times[..., None]) * actions
    torch.testing.assert_close(noisy[~mask], actions[~mask], rtol=0, atol=0)
    prediction = torch.randn_like(actions, requires_grad=True)
    raw = (prediction - (noise - actions)).square()
    loss = rtc.mask_loss(raw, mask)
    expected = torch.stack([raw[i, delay:].mean() for i, delay in enumerate(delays)])
    torch.testing.assert_close(loss.mean(dim=(1, 2)), expected)
    loss.mean().backward()
    assert prediction.grad[~mask].eq(0).all()
    assert prediction.grad[mask].abs().sum() > 0
    times_zero, mask_zero = rtc.condition_time(time, torch.zeros(3, dtype=torch.long), 5)
    assert torch.equal(times_zero, time[:, None].expand(-1, 5))
    assert torch.equal(rtc.mask_loss(raw, mask_zero), raw)


def test_per_action_time_and_adarms_match_individual_positions():
    device = torch.device("cpu")
    times = torch.tensor([[0.0, 0.3, 0.3], [0.0, 0.0, 0.7]])
    embedded = create_sinusoidal_pos_embedding(times, 8, 0.004, 4.0, device).float()
    norm = GemmaRMSNorm(8, cond_dim=8)
    torch.nn.init.normal_(norm.dense.weight)
    inputs = torch.randn(2, 3, 8, requires_grad=True)
    outputs, gates = norm(inputs, embedded)
    assert outputs.shape == gates.shape == inputs.shape
    for i in range(3):
        cond = create_sinusoidal_pos_embedding(times[:, i], 8, 0.004, 4.0, device).float()
        expected, expected_gate = norm(inputs[:, i : i + 1], cond)
        torch.testing.assert_close(outputs[:, i : i + 1], expected)
        torch.testing.assert_close(gates[:, i : i + 1], expected_gate)
    outputs.square().mean().backward()
    assert torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize(
    "kwargs", [{"max_delay": 0}, {"distribution": "bad"}, {"temperature": 0}, {"temperature": float("nan")}]
)
def test_invalid_rtc_config(kwargs):
    with pytest.raises(ValueError, match="RTC"):
        RTCConfig(**kwargs)


def test_training_config_opt_in_and_jax_rejection():
    original = get_config("pi05_panthera_lora")
    enabled = get_config("pi05_panthera_lora_rtc")
    assert original.model.pytorch_rtc_config is None
    assert enabled.model.pytorch_rtc_config == RTCConfig()
    assert enabled.model.pytorch_lora_rank == original.model.pytorch_lora_rank
    with pytest.raises(ValueError, match="action_horizon"):
        Pi0Config(action_horizon=4, pytorch_rtc_config=RTCConfig(max_delay=5))
    with pytest.raises(ValueError, match="PyTorch backend"):
        dataclasses.replace(enabled.model, pytorch_lora_rank=0).create(None)
