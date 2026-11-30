
"""XLeRobot observations and actions for OpenPI."""
import dataclasses

import numpy as np

from openpi import transforms

CAMERA_KEYS = {
    "head_rgb": "base_0_rgb",
    "left_wrist": "left_wrist_0_rgb",
    "right_wrist": "right_wrist_0_rgb",
}
JOINT_NAMES = (
    "Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2", "Jaw_2",
    "Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw",
)
ARM_DELTA_MASK = transforms.make_bool_mask(5, -1, 5, -1)


@dataclasses.dataclass(frozen=True)
class XLeRobotInputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        images = {}
        for camera, name in CAMERA_KEYS.items():
            image = np.asarray(data["images"][camera])
            if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
                image = image.transpose(1, 2, 0)
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"Invalid RGB shape for {camera}: {image.shape}")
            if np.issubdtype(image.dtype, np.floating):
                image = np.rint(np.clip(image, 0., 1.) * 255.).astype(np.uint8)
            if image.dtype != np.uint8:
                raise ValueError(f"Invalid RGB dtype for {camera}: {image.dtype}")
            images[name] = image
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (len(JOINT_NAMES),) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite 12-dimensional XLeRobot state, got {state.shape}")
        result = {"image": images, "image_mask": dict.fromkeys(images, np.True_), "state": state}
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != len(JOINT_NAMES) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid XLeRobot action chunk: {actions.shape}")
            result["actions"] = actions.copy()
        if "actions" in data and "subtask" in data:
            result["subtask"] = data["subtask"]
            result["action_loss_mask"] = data["action_loss_mask"]
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class XLeRobotOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :len(JOINT_NAMES)]}

