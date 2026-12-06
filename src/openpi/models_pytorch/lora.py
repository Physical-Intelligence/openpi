"""PyTorch LoRA for the language backbone and action expert, without extra dependencies."""

import math

import safetensors.torch
import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812


class LoRALinear(nn.Module):
    """Keep pretrained weight/bias names unchanged and add FP32 low-rank updates."""

    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=self.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=self.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = F.linear(inputs, self.weight, self.bias)
        update = F.linear(F.linear(inputs.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return base + (update * self.scaling).to(base.dtype)


def is_lora_parameter(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in {"lora_A", "lora_B"}


def configure_lora(model: nn.Module, rank: int, alpha: float) -> list[str]:
    """Freeze the entire base and adapt attention/MLP projections in both Gemmas."""
    if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive (alpha must be finite)")
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    last_language_layers = [
        f"{name}.{len(module) - 1}."
        for name, module in model.named_modules()
        if name.endswith(".language_model.layers") and isinstance(module, nn.ModuleList)
    ]
    # The flow-matching loss consumes only the expert outputs. In the last VLM
    # layer only K/V feed those outputs; its Q/output/MLP have no path to this loss.
    replacements = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and (".language_model.layers." in name or ".gemma_expert.model.layers." in name)
        and name.rsplit(".", 1)[-1] in targets
        and not (
            any(name.startswith(prefix) for prefix in last_language_layers)
            and name.rsplit(".", 1)[-1] not in {"k_proj", "v_proj"}
        )
    ]
    if not replacements:
        raise ValueError("No language/action-expert linear layers matched the LoRA targets")
    model.requires_grad_(requires_grad=False)
    for name, module in replacements:
        parent_name, child_name = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child_name, LoRALinear(module, rank, alpha))
    return [name for name, _ in replacements]


def load_training_weights(model: nn.Module, path: str) -> None:
    """Load a base or full LoRA checkpoint; only new adapter keys may be absent."""
    missing, unexpected = safetensors.torch.load_model(model, path, strict=False)
    invalid_missing = [name for name in missing if not is_lora_parameter(name)]
    # A full adapter checkpoint must contain all adapter parameters; a base contains none.
    adapter_keys = {name for name, _ in model.named_parameters() if is_lora_parameter(name)}
    missing_adapters = set(missing) & adapter_keys
    partial_adapters = bool(missing_adapters and missing_adapters != adapter_keys)
    if invalid_missing or unexpected or partial_adapters:
        raise RuntimeError(
            f"Incompatible checkpoint: missing_base={invalid_missing}, unexpected={unexpected}, "
            f"partial_adapters={partial_adapters}"
        )
