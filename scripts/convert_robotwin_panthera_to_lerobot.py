"""Convert RoboTwin Panthera single-arm HDF5 episodes to LeRobot format."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import h5py
import numpy as np

CAMERAS = {"image": "head_camera", "wrist_image": "wrist_camera"}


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


def load_episode(path: Path):
    with h5py.File(path, "r") as h5:
        state = np.asarray(h5["joint_action/vector"], dtype=np.float32)
        if state.ndim != 2 or state.shape[1] != 7 or len(state) < 2 or not np.isfinite(state).all():
            raise ValueError(f"{path}: expected finite [T>=2,7] state")
        images = {}
        for output_key, source_key in CAMERAS.items():
            values = h5[f"observation/{source_key}/rgb"]
            if len(values) != len(state):
                raise ValueError(f"{path}: image/state length mismatch for {output_key}")
            images[output_key] = [decode_image(values, i) for i in range(len(state) - 1)]
    # Observation at t is supervised by the next target at t+1; omit terminal frame.
    return state[:-1], state[1:], images


class Writer:
    def __init__(self, output_root: Path, repo_id: str, first_path: Path, fps: int):
        old_home = os.environ.get("HF_LEROBOT_HOME")
        os.environ["HF_LEROBOT_HOME"] = str(output_root)
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self._old_home = old_home
        self._module = __import__("lerobot.datasets.lerobot_dataset", fromlist=["*"])
        state, action, images = load_episode(first_path)
        h, w = images["image"][0].shape[:2]
        hw, ww = images["wrist_image"][0].shape[:2]
        self.dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=output_root / repo_id,
            fps=fps,
            robot_type="panthera-6dof",
            features={
                "image": {"dtype": "image", "shape": (3, h, w), "names": ["channels", "height", "width"]},
                "wrist_image": {"dtype": "image", "shape": (3, hw, ww), "names": ["channels", "height", "width"]},
                "state": {"dtype": "float32", "shape": (7,), "names": ["state"]},
                "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
            },
            use_videos=False,
        )

    def add_episode(self, path: Path, instruction: str):
        states, actions, images = load_episode(path)
        for state, action, image, wrist in zip(states, actions, images["image"], images["wrist_image"]):
            self.dataset.add_frame({
                "image": image, "wrist_image": wrist,
                "state": state, "actions": action,
            }, task=instruction)
        self.dataset.save_episode()

    def close(self):
        if self._old_home is None:
            os.environ.pop("HF_LEROBOT_HOME", None)
        else:
            os.environ["HF_LEROBOT_HOME"] = self._old_home


def convert(input_root: Path, output_root: Path, repo_id: str, fps: int, limit: int | None):
    files = sorted((input_root / "data").glob("episode*.hdf5"), key=lambda p: int(p.stem[7:]))
    if limit is not None:
        files = files[:limit]
    if not files:
        raise ValueError(f"No episode files under {input_root / 'data'}")
    target = output_root / repo_id
    if target.exists():
        shutil.rmtree(target)
    writer = Writer(output_root, repo_id, files[0], fps)
    try:
        for i, path in enumerate(files):
            writer.add_episode(path, load_instruction(input_root, int(path.stem[7:])))
            print(f"converted episode {i + 1}/{len(files)}: {path.name}", flush=True)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="robotwin_fruit_panthera")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    convert(args.input_root, args.output_root, args.repo_id, args.fps, args.limit)
