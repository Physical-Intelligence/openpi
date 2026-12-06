"""Training-time RTC: clean action prefixes and loss over future actions."""

import torch


def sample_delays(batch_size, config, device):
    """Sample independent delays in [0, max_delay), including ordinary training at zero."""
    if config.distribution == "uniform":
        return torch.randint(config.max_delay, (batch_size,), device=device)
    # Softmax avoids overflow for large max_delay or small temperatures.
    logits = -torch.arange(config.max_delay, dtype=torch.float32, device=device) / config.temperature
    return torch.multinomial(logits.softmax(dim=0), batch_size, replacement=True)


def condition_time(time, delays, horizon):
    """Return per-action times (zero means clean) and a mask of prediction targets."""
    predict_mask = torch.arange(horizon, device=time.device)[None, :] >= delays[:, None]
    times = time[:, None].expand(-1, horizon)
    return torch.where(predict_mask, times, 0.0), predict_mask


def mask_loss(losses, predict_mask):
    """Keep [B, H, A] output; its mean equally weights each sample's unmasked MSE."""
    horizon = losses.shape[1]
    weights = predict_mask.to(losses.dtype)
    weights = weights * (horizon / weights.sum(dim=1, keepdim=True).clamp_min(1))
    return losses * weights[:, :, None]
