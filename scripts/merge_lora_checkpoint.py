"""Export this project's full PyTorch LoRA checkpoint as ordinary model weights.

The input must contain both base weights and adapters, as saved by train_pytorch.py.
Pass the training alpha explicitly: it cannot be inferred from adapter tensors.
All computation runs on CPU. The original checkpoint is never modified.
"""

import argparse
from collections import Counter
import json
import logging
import math
import pathlib
import shutil
import tempfile

from safetensors import safe_open
import safetensors.torch
import torch

from openpi.models_pytorch.lora import is_lora_parameter


def resolve_checkpoint(path: pathlib.Path) -> pathlib.Path:
    """Accept a step directory or select the latest published step in an experiment."""
    path = path.expanduser().resolve()
    if (path / "model.safetensors").is_file():
        return path
    candidates = [
        child
        for child in path.iterdir()
        if child.is_dir() and child.name.isdecimal() and (child / "model.safetensors").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No model.safetensors or numbered checkpoints found in {path}")
    return max(candidates, key=lambda child: int(child.name))


@torch.no_grad()
def merge_weights(state: dict[str, torch.Tensor], *, alpha: float, dtype: str) -> dict[str, int]:
    """Merge in place, preserving non-adapted tensors and returning each layer's rank."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA alpha must be positive and finite")
    if dtype not in {"preserve", "float32"}:
        raise ValueError("dtype must be preserve or float32")
    prefixes = sorted({name.removesuffix(name.rsplit(".", 1)[-1]) for name in state if is_lora_parameter(name)})
    if not prefixes:
        raise ValueError("No lora_A/lora_B tensors found; this is not an unmerged LoRA checkpoint")

    # Validate every adapter before changing any weights. Adapter-only exports cannot be merged here.
    ranks = {}
    for prefix in prefixes:
        required = [prefix + suffix for suffix in ("weight", "lora_A", "lora_B")]
        missing = [name for name in required if name not in state]
        if missing:
            raise ValueError(f"Incomplete full LoRA checkpoint: missing {missing}")
        weight, matrix_a, matrix_b = (state[name] for name in required)
        if any(tensor.ndim != 2 or not tensor.is_floating_point() for tensor in (weight, matrix_a, matrix_b)):
            raise ValueError(f"Expected floating-point matrices at {prefix}")
        rank = matrix_a.shape[0]
        if rank <= 0 or matrix_b.shape != (weight.shape[0], rank) or matrix_a.shape[1] != weight.shape[1]:
            raise ValueError(f"Incompatible LoRA shapes at {prefix}")
        ranks[prefix.removesuffix(".")] = rank

    for index, prefix in enumerate(prefixes, start=1):
        weight = state[prefix + "weight"]
        matrix_a = state[prefix + "lora_A"]
        matrix_b = state[prefix + "lora_B"]
        # Keep the low-rank multiplication and addition in FP32, then round only once on export.
        merged = weight.float() + (matrix_b.float() @ matrix_a.float()) * (alpha / matrix_a.shape[0])
        target_dtype = weight.dtype if dtype == "preserve" else torch.float32
        merged = merged.to(target_dtype).contiguous()
        if not torch.isfinite(merged).all().item():
            raise ValueError(f"Nonfinite merged weights at {prefix}; check the checkpoint, alpha and output dtype")
        state[prefix + "weight"] = merged
        del state[prefix + "lora_A"], state[prefix + "lora_B"]
        if index % 25 == 0 or index == len(prefixes):
            logging.info("Merged %d/%d layers", index, len(prefixes))

    if dtype == "float32":
        for name, tensor in state.items():
            if tensor.is_floating_point():
                state[name] = tensor.float()
    return ranks


def export_checkpoint(
    checkpoint_dir: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    alpha: float,
    dtype: str = "preserve",
) -> dict:
    source = resolve_checkpoint(checkpoint_dir)
    output = output_dir.expanduser().resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Output must be separate from the source checkpoint directory")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    weight_path = source / "model.safetensors"
    logging.info("Reading %s on CPU", weight_path)
    with safe_open(weight_path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
        names = handle.keys()
        state = {name: handle.get_tensor(name) for name in names}
    # save_model records tied-weight aliases in metadata. Preserve these for strict loading.
    # Shared adapters are not produced by this project's LoRA implementation.
    if metadata and any(is_lora_parameter(key) or is_lora_parameter(value) for key, value in metadata.items()):
        raise ValueError("Shared LoRA tensors are unsupported; export a checkpoint with independent adapters")
    ranks = merge_weights(state, alpha=alpha, dtype=dtype)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.tmp-", dir=output.parent) as temporary:
        staged = pathlib.Path(temporary) / "checkpoint"
        staged.mkdir()
        merged_path = staged / "model.safetensors"
        logging.info("Writing %s", output / merged_path.name)
        safetensors.torch.save_file(state, merged_path, metadata=metadata)
        with safe_open(merged_path, framework="pt", device="cpu") as handle:
            names = handle.keys()
            if set(names) != set(state) or any(is_lora_parameter(name) for name in names):
                raise RuntimeError("Export validation failed: unexpected output tensor names")
            for name, tensor in state.items():
                if handle.get_slice(name).get_shape() != list(tensor.shape):
                    raise RuntimeError(f"Export validation failed: incorrect shape for {name}")

        has_assets = (source / "assets").is_dir()
        if has_assets:
            shutil.copytree(source / "assets", staged / "assets")
        else:
            logging.warning(
                "Source has no assets/ directory; provide normalization stats separately for policy inference"
            )
        manifest = {
            "format": "openpi_pytorch_merged_lora",
            "source_checkpoint": str(source),
            "source_step": int(source.name) if source.name.isdecimal() else None,
            "lora_alpha": alpha,
            "merged_layers": len(ranks),
            "layer_ranks": ranks,
            "output_dtype": dtype,
            "tensor_dtypes": dict(Counter(str(tensor.dtype) for tensor in state.values())),
            "tensor_count": len(state),
            "weight_size_bytes": merged_path.stat().st_size,
            "assets_copied": has_assets,
            "inference_model_overrides": {"pytorch_lora_rank": 0},
        }
        (staged / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {output}")
        staged.rename(output)
    logging.info("Exported %d merged layers and %d tensors to %s", len(ranks), len(state), output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=pathlib.Path, required=True, help="Step or experiment directory")
    parser.add_argument(
        "--output-dir", type=pathlib.Path, required=True, help="New directory; existing paths are refused"
    )
    parser.add_argument("--lora-alpha", type=float, required=True, help="Training alpha (32 for pi05_panthera_lora)")
    parser.add_argument(
        "--dtype", choices=("preserve", "float32"), default="preserve", help="Default: retain each base tensor's dtype"
    )
    parser.add_argument("--num-threads", type=int, default=4, help="CPU threads used by PyTorch")
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error("--num-threads must be positive")
    if not math.isfinite(args.lora_alpha) or args.lora_alpha <= 0:
        parser.error("--lora-alpha must be positive and finite")
    torch.set_num_threads(args.num_threads)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export_checkpoint(args.checkpoint_dir, args.output_dir, alpha=args.lora_alpha, dtype=args.dtype)
    print("Load using the original model/data configuration with pytorch_lora_rank=0.")


if __name__ == "__main__":
    main()
