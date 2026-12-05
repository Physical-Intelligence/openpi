"""Convert RoboTwin Panthera single-arm (7-DoF) or bimanual (14-DoF) HDF5 episodes to LeRobot format."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import h5py
import numpy as np

ARM_SPECS = {
    "single": {
        "dof": 7,
        "robot_type": "panthera-6dof",
        "cameras": {"image": "head_camera", "wrist_image": "wrist_camera"},
    },
    "bimanual": {
        "dof": 14,
        "robot_type": "panthera-6dof-bimanual",
        "cameras": {
            "image": "head_camera",
            "left_wrist_image": "left_camera",
            "right_wrist_image": "right_camera",
        },
    },
}


def decode_image(values, index):
    encoded = values[index]
    image = cv2.imdecode(np.frombuffer(bytes(encoded), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"JPEG decode failed at {values.name}[{index}]")
    # RoboTwin stores RGB arrays with cv2 JPEG encoding; decoding restores the same channel order.
    return image


def load_instruction(root: Path, episode: int) -> str:
    payload = json.loads((root / "instructions" / f"episode{episode}.json").read_text())
    seen = payload.get("seen")
    if not isinstance(seen, list) or not seen or not isinstance(seen[0], str):
        raise ValueError(f"Missing seen instruction for episode {episode}")
    return seen[0]


def resolve_arm_mode(path: Path, arm_mode: str) -> str:
    if arm_mode != "auto":
        return arm_mode
    with h5py.File(path, "r") as h5:
        dim = h5["joint_action/vector"].shape[1]
    for mode, spec in ARM_SPECS.items():
        if spec["dof"] == dim:
            return mode
    raise ValueError(f"{path}: unsupported joint_action/vector dim={dim}, expected 7 or 14")


def load_episode(path: Path, arm_mode: str):
    spec = ARM_SPECS[arm_mode]
    dof = spec["dof"]
    with h5py.File(path, "r") as h5:
        state = np.asarray(h5["joint_action/vector"], dtype=np.float32)
        if state.ndim != 2 or state.shape[1] != dof or len(state) < 2 or not np.isfinite(state).all():
            raise ValueError(f"{path}: expected finite [T>=2,{dof}] state")
        images = {}
        for output_key, source_key in spec["cameras"].items():
            values = h5[f"observation/{source_key}/rgb"]
            if len(values) != len(state):
                raise ValueError(f"{path}: image/state length mismatch for {output_key}")
            images[output_key] = [decode_image(values, i) for i in range(len(state) - 1)]
    # Observation at t is supervised by the next target at t+1; omit terminal frame.
    return state[:-1], state[1:], images


class Writer:
    def __init__(self, output_root: Path, repo_id: str, first_path: Path, fps: int, arm_mode: str):
        old_home = os.environ.get("HF_LEROBOT_HOME")
        os.environ["HF_LEROBOT_HOME"] = str(output_root)
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self._old_home = old_home
        self._arm_mode = arm_mode
        spec = ARM_SPECS[arm_mode]
        dof = spec["dof"]
        _, _, images = load_episode(first_path, arm_mode)
        features = {
            key: {
                "dtype": "image",
                "shape": (3, *frames[0].shape[:2]),
                "names": ["channels", "height", "width"],
            }
            for key, frames in images.items()
        }
        features["state"] = {"dtype": "float32", "shape": (dof,), "names": ["state"]}
        features["actions"] = {"dtype": "float32", "shape": (dof,), "names": ["actions"]}
        self.dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=output_root / repo_id,
            fps=fps,
            robot_type=spec["robot_type"],
            features=features,
            use_videos=False,
        )

    def add_episode(self, path: Path, instruction: str):
        states, actions, images = load_episode(path, self._arm_mode)
        camera_keys = list(images.keys())
        for i in range(len(states)):
            frame = {key: images[key][i] for key in camera_keys}
            frame["state"] = states[i]
            frame["actions"] = actions[i]
            self.dataset.add_frame(frame, task=instruction)
        self.dataset.save_episode()

    def close(self):
        if self._old_home is None:
            os.environ.pop("HF_LEROBOT_HOME", None)
        else:
            os.environ["HF_LEROBOT_HOME"] = self._old_home


def convert(input_root: Path, output_root: Path, repo_id: str, fps: int, limit: int | None, arm_mode: str):
    files = sorted((input_root / "data").glob("episode*.hdf5"), key=lambda p: int(p.stem[7:]))
    if limit is not None:
        files = files[:limit]
    if not files:
        raise ValueError(f"No episode files under {input_root / data}")
    resolved_mode = resolve_arm_mode(files[0], arm_mode)
    target = output_root / repo_id
    if target.exists():
        shutil.rmtree(target)
    writer = Writer(output_root, repo_id, files[0], fps, resolved_mode)
    try:
        for i, path in enumerate(files):
            writer.add_episode(path, load_instruction(input_root, int(path.stem[7:])))
            print(f"converted episode {i + 1}/{len(files)} ({resolved_mode}): {path.name}", flush=True)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="robotwin_panthera")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--arm-mode", choices=["auto", "single", "bimanual"], default="auto")
    args = parser.parse_args()
    convert(args.input_root, args.output_root, args.repo_id, args.fps, args.limit, args.arm_mode)
