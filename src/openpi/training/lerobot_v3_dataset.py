"""Reader for LeRobot datasets in the v3.0 format.

openpi pins a LeRobot release that reads datasets up to codebase version v2.1. Datasets recorded or converted with
recent LeRobot releases use the v3.0 layout instead, which stores many episodes per data and video file:

    meta/info.json                                   features, fps, path templates
    meta/tasks.parquet                               task string -> task_index
    meta/episodes/chunk-XXX/file-XXX.parquet         per-episode row range and video file/offset
    data/chunk-XXX/file-XXX.parquet                  frames of many episodes
    videos/<video_key>/chunk-XXX/file-XXX.mp4        frames of many episodes, concatenated in time

This module reads that layout and returns items in the same format as the pinned `LeRobotDataset`, so the rest of
the openpi data pipeline (repack transforms, normalization, `PromptFromLeRobotTask`) works unchanged.
"""

from collections.abc import Sequence
import json
import logging
import pathlib
from typing import Any, SupportsIndex

import datasets
import huggingface_hub
from lerobot.common import constants as lerobot_constants
from lerobot.common.datasets import utils as lerobot_utils
from lerobot.common.datasets import video_utils as lerobot_video_utils
import numpy as np
import packaging.version
import pandas as pd
import torch

INFO_PATH = "meta/info.json"
TASKS_PATH = "meta/tasks.parquet"
EPISODES_DIR = "meta/episodes"

# Allowed difference between a requested and a decoded video timestamp, matching LeRobot's default.
TOLERANCE_S = 1e-4

V3 = packaging.version.Version("3.0")


def default_root(repo_id: str) -> pathlib.Path:
    """Local directory LeRobot uses for `repo_id`."""
    return lerobot_constants.HF_LEROBOT_HOME / repo_id


def is_v3_dataset(repo_id: str, root: pathlib.Path | None = None) -> bool:
    """Whether `repo_id` should be read with this module instead of the pinned LeRobot release.

    A local copy decides by its `codebase_version`. Otherwise the Hub's version tags decide: a dataset that still
    has a v2.x tag is left to the pinned LeRobot release (which downloads that tag), one with only v3.x tags is v3.
    """
    root = root or default_root(repo_id)
    if (root / INFO_PATH).exists():
        return _codebase_version(root).major == V3.major

    majors = {v.major for v in lerobot_utils.get_repo_versions(repo_id)}
    return V3.major in majors and not any(major < V3.major for major in majors)


def _codebase_version(root: pathlib.Path) -> packaging.version.Version:
    info = json.loads((root / INFO_PATH).read_text())
    return packaging.version.parse(info["codebase_version"])


class LeRobotV3DatasetMetadata:
    """Metadata of a v3.0 LeRobot dataset: info, tasks and per-episode file locations."""

    def __init__(self, repo_id: str, root: pathlib.Path | None = None):
        self.repo_id = repo_id
        self.root = root or default_root(repo_id)
        self._revision: str | None = None
        if not (self.root / INFO_PATH).exists():
            self._download(allow_patterns="meta/")

        self.info = lerobot_utils.load_info(self.root)
        version = packaging.version.parse(self.info["codebase_version"])
        if version.major != V3.major:
            raise ValueError(f"{repo_id} at {self.root} is a {version} dataset, expected v3.x.")

        self.tasks = _load_tasks(self.root / TASKS_PATH)
        self.episodes = _load_episodes(self.root / EPISODES_DIR, self.video_keys)
        logging.info(f"Reading {repo_id} ({version}) from {self.root}: {len(self.episodes)} episodes.")

    @property
    def fps(self) -> int:
        return self.info["fps"]

    @property
    def features(self) -> dict[str, dict]:
        return self.info["features"]

    @property
    def video_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def camera_keys(self) -> list[str]:
        return [key for key, ft in self.features.items() if ft["dtype"] in ("video", "image")]

    @property
    def total_frames(self) -> int:
        return self.info["total_frames"]

    def data_paths(self) -> list[pathlib.Path]:
        """Data files in frame order, as listed by the episodes metadata."""
        return self._file_paths(self.info["data_path"], "data")

    def video_paths(self, video_key: str) -> list[pathlib.Path]:
        return self._file_paths(self.info["video_path"], f"videos/{video_key}", video_key=video_key)

    def video_path(self, episode_index: int, video_key: str) -> pathlib.Path:
        return self.root / self.info["video_path"].format(
            video_key=video_key,
            chunk_index=int(self.episodes.at[episode_index, f"videos/{video_key}/chunk_index"]),
            file_index=int(self.episodes.at[episode_index, f"videos/{video_key}/file_index"]),
        )

    def video_from_timestamp(self, episode_index: int, video_key: str) -> float:
        """Time in the video file at which `episode_index` starts."""
        return float(self.episodes.at[episode_index, f"videos/{video_key}/from_timestamp"])

    def download_files(self) -> None:
        """Downloads data and videos that are missing locally."""
        paths = self.data_paths() + [p for key in self.video_keys for p in self.video_paths(key)]
        if missing := sorted(str(p.relative_to(self.root)) for p in paths if not p.exists()):
            self._download(allow_patterns=missing)

    def _file_paths(self, template: str, prefix: str, **fields: str) -> list[pathlib.Path]:
        files = self.episodes[[f"{prefix}/chunk_index", f"{prefix}/file_index"]].drop_duplicates()
        return [
            self.root / template.format(chunk_index=chunk, file_index=file, **fields)
            for chunk, file in sorted(files.itertuples(index=False))
        ]

    def _download(self, allow_patterns: str | list[str]) -> None:
        if self._revision is None:
            self._revision = lerobot_utils.get_safe_version(self.repo_id, f"v{V3}")
        huggingface_hub.snapshot_download(
            self.repo_id,
            repo_type="dataset",
            revision=self._revision,
            local_dir=self.root,
            allow_patterns=allow_patterns,
        )


def _load_tasks(path: pathlib.Path) -> dict[int, str]:
    """Maps task_index to task string. LeRobot stores the task strings as the index of `tasks.parquet`."""
    tasks = pd.read_parquet(path)
    names = tasks["task"] if "task" in tasks.columns else tasks.index
    return {int(index): str(name) for index, name in zip(tasks["task_index"], names, strict=True)}


def _load_episodes(episodes_dir: pathlib.Path, video_keys: Sequence[str]) -> pd.DataFrame:
    """Loads the per-episode table, indexed by episode_index. Per-episode stats columns are not needed here."""
    columns = ["episode_index", "dataset_from_index", "dataset_to_index", "data/chunk_index", "data/file_index"]
    for key in video_keys:
        columns += [f"videos/{key}/chunk_index", f"videos/{key}/file_index", f"videos/{key}/from_timestamp"]

    paths = sorted(episodes_dir.glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata found in {episodes_dir}.")
    episodes = pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
    return episodes.set_index("episode_index", verify_integrity=True).sort_index()


class LeRobotV3Dataset(torch.utils.data.Dataset):
    """Random-access dataset over a v3.0 LeRobot dataset.

    Items match the pinned `LeRobotDataset`: numeric features as tensors, cameras as float32 (C, H, W) in [0, 1],
    `task` as a string, and for every key in `delta_timestamps` a stacked chunk plus a `<key>_is_pad` mask for steps
    past either end of the episode (those steps repeat the episode's first or last frame).
    """

    def __init__(
        self,
        meta: LeRobotV3DatasetMetadata,
        *,
        delta_timestamps: dict[str, list[float]] | None = None,
        video_backend: str | None = None,
        download: bool = True,
    ):
        self.meta = meta
        self.video_backend = video_backend or lerobot_video_utils.get_safe_default_codec()

        self.delta_indices = None
        if delta_timestamps is not None:
            lerobot_utils.check_delta_timestamps(delta_timestamps, meta.fps, TOLERANCE_S)
            self.delta_indices = lerobot_utils.get_delta_indices(delta_timestamps, meta.fps)
            if unsupported := set(self.delta_indices) & set(meta.video_keys):
                raise ValueError(f"delta_timestamps on video features are not supported: {sorted(unsupported)}")

        if download:
            meta.download_files()

        # Passing the features explicitly also skips the feature metadata embedded in the files, which `datasets>=4`
        # (used by recent LeRobot) writes in a form the installed `datasets` can't parse.
        self.hf_dataset = datasets.load_dataset(
            "parquet",
            data_files=[str(p) for p in meta.data_paths()],
            features=lerobot_utils.get_hf_features_from_features(meta.features),
            split="train",
        )
        if len(self.hf_dataset) != meta.total_frames:
            raise ValueError(
                f"{meta.repo_id}: data files hold {len(self.hf_dataset)} frames, info.json says {meta.total_frames}."
            )
        self.hf_dataset.set_transform(lerobot_utils.hf_transform_to_torch)

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: SupportsIndex) -> dict[str, Any]:
        idx = index.__index__()
        item = self.hf_dataset[idx]
        ep_idx = int(item["episode_index"])

        if self.delta_indices is not None:
            item.update(self._query_chunks(idx, ep_idx))

        for key in self.meta.video_keys:
            timestamp = self.meta.video_from_timestamp(ep_idx, key) + float(item["timestamp"])
            frames = lerobot_video_utils.decode_video_frames(
                self.meta.video_path(ep_idx, key), [timestamp], TOLERANCE_S, self.video_backend
            )
            item[key] = frames.squeeze(0)

        item["task"] = self.meta.tasks[int(item["task_index"])]
        return item

    def _query_chunks(self, idx: int, ep_idx: int) -> dict[str, torch.Tensor]:
        ep_start = int(self.meta.episodes.at[ep_idx, "dataset_from_index"])
        ep_end = int(self.meta.episodes.at[ep_idx, "dataset_to_index"])

        result = {}
        for key, deltas in self.delta_indices.items():
            positions = np.array([idx + d for d in deltas])
            rows = np.clip(positions, ep_start, ep_end - 1).tolist()
            result[key] = torch.stack(self.hf_dataset[rows][key])
            result[f"{key}_is_pad"] = torch.from_numpy((positions < ep_start) | (positions >= ep_end))
        return result
