"""Transforms for RoboTwin Panthera single-arm demonstrations."""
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
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base = _image(data["image"])
        wrist = _image(data["wrist_image"])
        result = {
            "state": np.asarray(data["state"], dtype=np.float32),
            "image": {
                "base_0_rgb": base,
                "left_wrist_0_rgb": wrist,
                "right_wrist_0_rgb": np.zeros_like(base),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
            "prompt": data["prompt"],
        }
        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)
        return result


@dataclasses.dataclass(frozen=True)
class PantheraOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :7])}
