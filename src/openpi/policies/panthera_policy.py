"""Transforms for RoboTwin Panthera single-arm and bimanual demonstrations."""
import dataclasses
import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model


def _image(value):
    value = np.asarray(value)
    if value.ndim == 3 and value.shape[0] == 3:
        value = einops.rearrange(value, "c h w -> h w c")
    if np.issubdtype(value.dtype, np.floating):
        value = (255 * value).clip(0, 255).astype(np.uint8)
    return value


@dataclasses.dataclass(frozen=True)
class PantheraInputs(transforms.DataTransformFn):
    """Map Panthera single-arm or bimanual observations to OpenPI model inputs."""

    model_type: _model.ModelType
    bimanual: bool = False

    def __call__(self, data: dict) -> dict:
        base = _image(data["image"])
        if self.bimanual:
            left_wrist = _image(data["left_wrist_image"])
            right_wrist = _image(data["right_wrist_image"])
            right_mask = np.True_
        else:
            left_wrist = _image(data["wrist_image"])
            right_wrist = np.zeros_like(base)
            right_mask = np.False_

        result = {
            "state": np.asarray(data["state"], dtype=np.float32),
            "image": {
                "base_0_rgb": base,
                "left_wrist_0_rgb": left_wrist,
                "right_wrist_0_rgb": right_wrist,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": right_mask,
            },
            "prompt": data["prompt"],
        }
        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)
        return result


@dataclasses.dataclass(frozen=True)
class PantheraOutputs(transforms.DataTransformFn):
    """Slice model actions to Panthera DOF (7 for single-arm, 14 for bimanual)."""

    action_dim: int = 7

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., : self.action_dim])}
