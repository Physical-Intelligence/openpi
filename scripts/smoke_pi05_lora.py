"""Verify full-size, pretrained PI05 LoRA forward/backward/update on one CUDA GPU.

Synthetic inputs exercise the model; --data real uses the configured dataset,
normalization statistics, tokenizer and regular training data loader.
"""

import argparse
import dataclasses
import hashlib
import json
import pathlib
import time

import jax
import safetensors.torch
import torch

from openpi.models.model import Observation
from openpi.models_pytorch.lora import is_lora_parameter
from openpi.models_pytorch.lora import load_training_weights
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training import config as training_config
from openpi.training import data_loader


def frozen_digest(model):
    """Hash every byte of every frozen parameter, rather than sampling weights."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def branch(name):
    return "action_expert" if ".gemma_expert." in name else "language_backbone"


def synthetic_batch(config, device):
    images = {
        key: torch.rand(1, 3, 224, 224, device=device) * 2 - 1
        for key in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    }
    observation = Observation(
        images=images,
        image_masks={key: torch.ones(1, dtype=torch.bool, device=device) for key in images},
        state=torch.zeros(1, config.action_dim, device=device),
        tokenized_prompt=torch.randint(1, 2048, (1, config.max_token_len), device=device),
        tokenized_prompt_mask=torch.ones(1, config.max_token_len, dtype=torch.bool, device=device),
    )
    actions = torch.randn(1, config.action_horizon, config.action_dim, device=device) * 0.1
    return observation, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pi05_panthera_lora")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--data", choices=("synthetic", "real"), default="synthetic")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("At least two steps are needed to check A gradients after zero-initialized B updates")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This smoke test requires a CUDA GPU")
    torch.set_num_threads(8)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda:0")
    config = training_config.get_config(args.config)
    if not config.model.pytorch_lora_rank:
        raise ValueError("The selected config must enable PyTorch LoRA")
    start = time.perf_counter()
    print(f"Building pretrained PI05 on {torch.cuda.get_device_name(0)}", flush=True)
    model = PI0Pytorch(config.model)
    weight_path = pathlib.Path(config.pytorch_weight_path) / "model.safetensors"
    load_training_weights(model, str(weight_path))
    model.to(device).train()
    model.gradient_checkpointing_enable()
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(is_lora_parameter(name) for name in trainable)
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_count = sum(p.numel() for p in trainable.values())
    print(f"LoRA modules={len(model.lora_modules)}, trainable={trainable_count}, frozen={frozen_count}", flush=True)
    before_base = frozen_digest(model)
    initial_adapters = {name: p.detach().cpu().clone() for name, p in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=config.lr_schedule.peak_lr, weight_decay=0.0)

    if args.data == "real":
        loader = data_loader.create_data_loader(
            dataclasses.replace(config, batch_size=1, num_workers=0), framework="pytorch", shuffle=False
        )
        observation, actions = next(iter(loader))
        observation = jax.tree.map(lambda x: x.to(device), observation)
        actions = actions.to(device, dtype=torch.float32)
    else:
        observation, actions = synthetic_batch(config.model, device)
    noise = torch.randn_like(actions)
    flow_time = torch.full((actions.shape[0],), 0.5, device=device)
    rtc_kwargs = {}
    if config.model.pytorch_rtc_config is not None:
        # Fix a nonzero delay so the smoke run always tests clean-prefix training.
        delay = min(2, config.model.pytorch_rtc_config.max_delay - 1)
        if delay == 0:
            raise ValueError("RTC smoke testing requires max_delay > 1")
        rtc_kwargs["rtc_delays"] = torch.full((actions.shape[0],), delay, device=device, dtype=torch.long)
    history = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        # Reuse the batch, flow noise/time, and augmentation RNG for a controlled short run.
        torch.manual_seed(123)
        torch.cuda.manual_seed_all(123)
        losses = model(observation, actions, noise=noise, time=flow_time, **rtc_kwargs)
        assert losses.shape == actions.shape
        assert torch.isfinite(losses).all(), "Nonfinite forward loss"
        if config.model.pytorch_rtc_config is not None:
            masked_steps = losses.eq(0).all(dim=-1)
            assert masked_steps.any(), "RTC smoke run must exercise a nonempty clean prefix"
            assert (~masked_steps).any(), "RTC must leave future actions to train"
        loss = losses.mean()
        loss.backward()
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad), "Frozen base has gradients"
        grad_squares = {
            f"{group}.{matrix}": 0.0
            for group in ("language_backbone", "action_expert")
            for matrix in ("lora_A", "lora_B")
        }
        missing_grads = []
        for name, p in trainable.items():
            if p.grad is None:
                missing_grads.append(name)
                continue
            assert torch.isfinite(p.grad).all(), f"Nonfinite gradient: {name}"
            grad_squares[f"{branch(name)}.{name.rsplit('.', 1)[-1]}"] += p.grad.float().square().sum().item()
        grad_norms = {key: value**0.5 for key, value in grad_squares.items()}
        assert not missing_grads, f"Trainable adapters are disconnected from the loss: {missing_grads}"
        for group in ("language_backbone", "action_expert"):
            assert grad_norms[f"{group}.lora_B"] > 0, f"No B gradient in {group}"
            if step > 0:
                assert grad_norms[f"{group}.lora_A"] > 0, f"No A gradient in {group}"
        total_grad_norm = torch.nn.utils.clip_grad_norm_(trainable.values(), config.optimizer.clip_gradient_norm)
        assert torch.isfinite(total_grad_norm)
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in trainable.values()), "Nonfinite adapter after optimizer step"
        torch.cuda.synchronize()
        result = {
            "step": step + 1,
            "loss": loss.item(),
            "gradient_norm": total_grad_norm.item(),
            "adapter_gradient_norms": grad_norms,
            "adapter_parameters_without_grad": missing_grads,
            "seconds": time.perf_counter() - step_start,
        }
        history.append(result)
        print(json.dumps(result), flush=True)

    changes = {
        f"{group}.{matrix}": 0 for group in ("language_backbone", "action_expert") for matrix in ("lora_A", "lora_B")
    }
    max_changes = dict.fromkeys(changes, 0.0)
    for name, p in trainable.items():
        key = f"{branch(name)}.{name.rsplit('.', 1)[-1]}"
        delta = (p.detach().cpu() - initial_adapters[name]).abs().max().item()
        changes[key] += int(delta > 0)
        max_changes[key] = max(max_changes[key], delta)
    assert all(count > 0 for count in changes.values()), f"Adapters did not update in every branch/matrix: {changes}"
    assert sum(changes.values()) == len(trainable), "Some trainable adapter tensors did not update"
    if rtc_kwargs:
        model.eval()
        # Zero-delay RTC must reduce to ordinary flow matching on identical inputs.
        # Scalar and per-position conditioning use different GEMM shapes. Check
        # mathematical parity in FP32, excluding BF16/TF32 rounding amplification.
        torch.set_float32_matmul_precision("highest")
        parameter_dtypes = {name: p.dtype for name, p in model.named_parameters()}
        model.float()
        with torch.no_grad():
            torch.manual_seed(123)
            rtc_zero = model(
                observation, actions, noise=noise, time=flow_time, rtc_delays=torch.zeros_like(rtc_kwargs["rtc_delays"])
            )
            model.config = dataclasses.replace(config.model, pytorch_rtc_config=None)
            torch.manual_seed(123)
            plain = model(observation, actions, noise=noise, time=flow_time)
            model.config = config.model
        torch.testing.assert_close(rtc_zero, plain, rtol=1e-4, atol=1e-5)
        for name, parameter in model.named_parameters():
            parameter.data = parameter.data.to(parameter_dtypes[name])
        # Preserve exactly the model-space prefix through all denoising steps.
        sampled = model.sample_actions(
            device, observation, noise=noise, num_steps=2, prev_actions=actions, prefix_len=delay
        )
        assert torch.equal(sampled[:, :delay], actions[:, :delay])
        assert sampled.shape == actions.shape
        assert torch.isfinite(sampled).all()
    after_base = frozen_digest(model)
    assert before_base == after_base, "Frozen base parameter bytes changed"
    adapter_state = {name: p.detach().cpu().contiguous() for name, p in trainable.items()}
    adapter_path = args.output_dir / "adapter.safetensors"
    safetensors.torch.save_file(adapter_state, adapter_path)
    # Verify adapter-only serialization and restoration on this exact architecture.
    with torch.no_grad():
        for p in trainable.values():
            p.zero_()
    model.load_state_dict(safetensors.torch.load_file(adapter_path, device=str(device)), strict=False)
    assert all(torch.equal(p.detach().cpu(), adapter_state[name]) for name, p in trainable.items())
    report = {
        "status": "passed",
        "config": config.name,
        "input_source": args.data,
        "python_executable": __import__("sys").executable,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "base_checkpoint": str(weight_path),
        "lora_rank": config.model.pytorch_lora_rank,
        "lora_alpha": config.model.pytorch_lora_alpha,
        "rtc_training": dataclasses.asdict(config.model.pytorch_rtc_config)
        if config.model.pytorch_rtc_config is not None
        else None,
        "rtc_checks": ["clean_prefix_loss", "zero_delay_parity", "prefix_sampling"] if rtc_kwargs else [],
        "lora_modules": len(model.lora_modules),
        "trainable_parameters": trainable_count,
        "frozen_parameters": frozen_count,
        "loss_shape": list(losses.shape),
        "image_shapes": {k: list(v.shape) for k, v in observation.images.items()},
        "token_shape": list(observation.tokenized_prompt.shape),
        "steps": history,
        "updated_parameter_tensors": changes,
        "max_parameter_changes": max_changes,
        "frozen_sha256_before": before_base,
        "frozen_sha256_after": after_base,
        "frozen_base_unchanged": True,
        "adapter_roundtrip_passed": True,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.output_dir / "model_config.json").write_text(json.dumps(dataclasses.asdict(config.model), indent=2))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
