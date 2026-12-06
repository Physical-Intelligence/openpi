import json

import pytest
from safetensors import safe_open
import safetensors.torch
import torch
from torch import nn

from openpi.models_pytorch.lora import LoRALinear

from . import merge_lora_checkpoint as exporter


class ToyModel(nn.Module):
    def __init__(self, *, lora: bool):
        super().__init__()
        self.proj = nn.Linear(8, 4)
        self.head = nn.Linear(4, 3)
        self.embedding = nn.Embedding(3, 4)
        self.embedding.weight = self.head.weight
        if lora:
            self.proj = LoRALinear(self.proj, rank=2, alpha=6)

    def forward(self, inputs):
        return self.head(self.proj(inputs))


def test_export_strict_load_matches_lora_and_preserves_assets_and_tied_weights(tmp_path):
    torch.manual_seed(42)
    model = ToyModel(lora=True)
    with torch.no_grad():
        model.proj.lora_B.normal_()
    source = tmp_path / "1000"
    source.mkdir()
    weight_path = source / "model.safetensors"
    safetensors.torch.save_model(model, weight_path)
    original_bytes = weight_path.read_bytes()
    assets = source / "assets" / "local" / "test"
    assets.mkdir(parents=True)
    (assets / "norm_stats.json").write_text('{"norm_stats": {}}\n')
    (source / "optimizer.pt").write_bytes(b"not needed for inference")
    (source / "metadata.pt").write_bytes(b"must not unpickle training metadata")
    output = tmp_path / "merged"
    manifest = exporter.export_checkpoint(source, output, alpha=6)
    restored = ToyModel(lora=False)
    safetensors.torch.load_model(restored, output / "model.safetensors", strict=True)
    inputs = torch.randn(5, 8)
    torch.testing.assert_close(restored(inputs), model(inputs), rtol=1e-5, atol=1e-6)
    assert torch.equal(restored.head.weight, model.head.weight)
    assert restored.embedding.weight is restored.head.weight
    assert torch.equal(restored.proj.bias, model.proj.bias)
    assert weight_path.read_bytes() == original_bytes
    assert (output / "assets/local/test/norm_stats.json").read_bytes() == (assets / "norm_stats.json").read_bytes()
    assert not (output / "optimizer.pt").exists()
    assert not (output / "metadata.pt").exists()
    assert manifest["merged_layers"] == 1
    assert manifest["inference_model_overrides"] == {"pytorch_lora_rank": 0}
    assert json.loads((output / "export_manifest.json").read_text())["source_step"] == 1000
    with safe_open(output / "model.safetensors", framework="pt") as handle:
        names = handle.keys()
        assert not any("lora_" in key for key in names)
        assert handle.metadata()
    with pytest.raises(FileExistsError):
        exporter.export_checkpoint(source, output, alpha=6)


@pytest.mark.parametrize("dtype", ["preserve", "float32"])
def test_bfloat16_rounding_and_float32_option(dtype):
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    matrix_a = torch.tensor([[0.03125, 0.0625]])
    matrix_b = torch.tensor([[0.125], [0.25]])
    state = {"weight": weight.clone(), "bias": weight[0].clone(), "lora_A": matrix_a, "lora_B": matrix_b}
    # Independent FP64 reference; these power-of-two values are exactly representable.
    expected = weight.double() + 3 * matrix_b.double() @ matrix_a.double()
    exporter.merge_weights(state, alpha=3, dtype=dtype)
    target_dtype = torch.bfloat16 if dtype == "preserve" else torch.float32
    assert state["weight"].dtype == target_dtype
    assert state["bias"].dtype == target_dtype
    assert torch.equal(state["weight"], expected.to(target_dtype))
    assert set(state) == {"weight", "bias"}


@pytest.mark.parametrize("missing", ["weight", "lora_A", "lora_B"])
def test_incomplete_checkpoints_are_rejected(missing):
    state = {"weight": torch.ones(4, 8), "lora_A": torch.ones(2, 8), "lora_B": torch.ones(4, 2)}
    del state[missing]
    with pytest.raises(ValueError, match="Incomplete full LoRA checkpoint"):
        exporter.merge_weights(state, alpha=4, dtype="preserve")


def test_mismatched_shapes_and_already_merged_weights_are_rejected():
    state = {"weight": torch.ones(4, 8), "lora_A": torch.ones(2, 7), "lora_B": torch.ones(4, 2)}
    with pytest.raises(ValueError, match="Incompatible LoRA shapes"):
        exporter.merge_weights(state, alpha=4, dtype="preserve")
    with pytest.raises(ValueError, match="No lora_A/lora_B"):
        exporter.merge_weights({"weight": state["weight"]}, alpha=4, dtype="preserve")


@pytest.mark.parametrize("alpha", [0, -1, float("inf"), float("nan")])
def test_invalid_alpha_is_rejected(alpha):
    with pytest.raises(ValueError, match="alpha must be positive and finite"):
        exporter.merge_weights({}, alpha=alpha, dtype="preserve")


@pytest.mark.parametrize("adapter_value", [float("nan"), float("inf"), 1e5])
def test_nonfinite_merge_or_dtype_overflow_leaves_no_export(tmp_path, adapter_value):
    source = tmp_path / "source"
    source.mkdir()
    state = {
        "weight": torch.ones(2, 2, dtype=torch.float16),
        "lora_A": torch.ones(1, 2),
        "lora_B": torch.full((2, 1), adapter_value),
    }
    safetensors.torch.save_file(state, source / "model.safetensors")
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="Nonfinite merged weights"):
        exporter.export_checkpoint(source, output, alpha=2)
    assert not output.exists()


def test_latest_checkpoint_ignores_temporary_and_empty_directories(tmp_path):
    for name in ["9000", "10000", "tmp_11000", "12000", "13000_merged"]:
        (tmp_path / name).mkdir()
        if name != "12000":
            (tmp_path / name / "model.safetensors").touch()
    assert exporter.resolve_checkpoint(tmp_path) == tmp_path / "10000"
    with pytest.raises(ValueError, match="Output must be separate"):
        exporter.export_checkpoint(tmp_path / "10000", tmp_path / "10000" / "merged", alpha=32)


def test_write_failure_does_not_publish_partial_output(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    safetensors.torch.save_model(LoRALinear(nn.Linear(2, 2), rank=1, alpha=2), source / "model.safetensors")

    def fail_write(*args, **kwargs):
        raise OSError("Simulated full disk")

    monkeypatch.setattr(safetensors.torch, "save_file", fail_write)
    with pytest.raises(OSError, match="Simulated full disk"):
        exporter.export_checkpoint(source, tmp_path / "merged", alpha=2)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["source"]
