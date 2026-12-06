"""Panthera sim/real datasets in canonical absolute joint coordinates."""

import csv
import dataclasses
import hashlib
import io
import json
import math
import os
import pathlib
from typing import Literal

import h5py
import numpy as np
from PIL import Image
import torch


@dataclasses.dataclass(frozen=True)
class PantheraMixtureConfig:
    sim_repo_id: str = "local/panthera_pillbottle"
    real_root: str = ""
    mapping_path: str = "./assets/panthera_real_mapping.json"
    real_fraction: float = 0.5
    split: Literal["train", "validation"] = "train"
    split_seed: int = 42
    validation_fraction: float = 0.2
    epoch_samples: int = 8192
    sim_pad_tail: bool = False
    real_selection_path: str | None = None

    def __post_init__(self):
        if not 0 < self.real_fraction < 1:
            raise ValueError("real_fraction must be strictly between 0 and 1")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be strictly between 0 and 1")
        if self.split not in ("train", "validation"):
            raise ValueError("split must be train or validation")
        if self.epoch_samples < 1:
            raise ValueError("epoch_samples must be positive")


def _resolve_real_root(config) -> pathlib.Path:
    real_root = config.real_root or os.environ.get("PANTHERA_REAL_ROOT", "")
    if not real_root:
        raise ValueError("PantheraMixtureConfig.real_root (or PANTHERA_REAL_ROOT env var) must be set")
    return pathlib.Path(real_root)


def split_groups(groups, config):
    """Split original episodes, keeping every derived segment in the same partition."""
    groups = np.array(sorted(set(groups)), dtype=np.int64)
    if len(groups) < 2:
        raise ValueError("At least two original episodes are needed for train/validation")
    groups = np.random.default_rng(config.split_seed).permutation(groups)
    count = min(len(groups) - 1, max(1, math.ceil(len(groups) * config.validation_fraction)))
    selected = groups[:count] if config.split == "validation" else groups[count:]
    return set(map(int, selected))


class ActionMapping:
    """Map real absolute state/targets into sim joint order, radians and [closed=0, open=1]."""

    def __init__(self, path):
        if not pathlib.Path(path).is_file():
            raise ValueError(
                f"Action mapping not found: {path}. Fill docs/panthera_real_mapping.example.json "
                "with calibrated values and save to the configured mapping_path."
            )
        self.document = json.loads(pathlib.Path(path).read_text())
        doc = self.document
        if doc.get("schema") != "panthera-affine-v1" or doc.get("verified") is not True:
            raise ValueError("Supply a verified panthera-affine-v1 mapping; template values are not calibration")
        if not isinstance(doc.get("evidence"), str) or not doc["evidence"].strip():
            raise ValueError("Mapping evidence must describe the control code or measured calibration")
        self.order = np.asarray(doc["arm_indices"])
        self.scale = np.asarray(doc["arm_scale"], dtype=np.float64)
        self.offset = np.asarray(doc["arm_offset"], dtype=np.float64)
        if (
            self.order.shape != (6,)
            or self.order.dtype.kind not in "iu"
            or sorted(self.order.tolist()) != list(range(6))
        ):
            raise ValueError("arm_indices must be a permutation of 0..5")
        if self.scale.shape != (6,) or self.offset.shape != (6,):
            raise ValueError("arm_scale and arm_offset must each contain six values")
        if not np.isfinite(self.scale).all() or not np.isfinite(self.offset).all() or np.any(self.scale == 0):
            raise ValueError("Arm mapping must be finite and invertible")
        self.grippers = {}
        for key in ("state", "action"):
            ends = np.asarray(doc[f"gripper_{key}_closed_open"], dtype=np.float64)
            if ends.shape != (2,) or not np.isfinite(ends).all() or ends[0] == ends[1]:
                raise ValueError(f"gripper_{key}_closed_open must contain two distinct finite endpoints")
            self.grippers[key] = ends

    def forward(self, values, *, kind):
        values = np.asarray(values)
        if values.shape[-1] != 7 or not np.isfinite(values).all():
            raise ValueError("Expected finite seven-dimensional Panthera values")
        result = np.empty(values.shape, dtype=np.float32)
        result[..., :6] = values[..., self.order] * self.scale + self.offset
        closed, opened = self.grippers[kind]
        result[..., 6] = (values[..., 6] - closed) / (opened - closed)
        return result

    def inverse_actions(self, values):
        values = np.asarray(values)
        result = np.empty(values.shape, dtype=np.float32)
        result[..., self.order] = (values[..., :6] - self.offset) / self.scale
        closed, opened = self.grippers["action"]
        result[..., 6] = values[..., 6] * (opened - closed) + closed
        return result


class CleanRealDataset:
    """Read absolute actions only at validated clean_v2 starts, without padding or delta conversion."""

    def __init__(self, config, *, mapping=None):
        self.root = _resolve_real_root(config)
        self.mapping = mapping
        if (self.root / "INCOMPLETE").exists():
            raise ValueError("clean_v2 export is INCOMPLETE")
        if json.loads((self.root / "validation_report.json").read_text()).get("passed") is not True:
            raise ValueError("clean_v2 validation did not pass")
        manifest = json.loads((self.root / "collection_manifest.json").read_text())
        if manifest.get("schema") != "panthera-real-feedback-split-v2":
            raise ValueError("Expected clean_v2 manifest")
        self.episodes = manifest["episodes"]
        self.original_episodes = split_groups([ep["original_episode"] for ep in self.episodes.values()], config)
        with (self.root / "training_samples.csv").open() as stream:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        self.samples = [r for r in rows if r["original_episode"] in self.original_episodes]
        if config.real_selection_path is not None:
            selection = json.loads(pathlib.Path(config.real_selection_path).read_text())
            source_hash = hashlib.sha256((self.root / "collection_manifest.json").read_bytes()).hexdigest()
            if selection["source_manifest_sha256"] != source_hash:
                raise ValueError("Real selection source manifest changed")
            selected = set(selection["selected_segments"])
            if not selected or not selected.issubset({int(ep) for ep in self.episodes}):
                raise ValueError("Invalid selected real segments")
            self.samples = [r for r in self.samples if r["segment_episode"] in selected]
        if not self.samples:
            raise ValueError("No valid real samples in selected split")
        for row in self.samples:
            ep = self.episodes[str(row["segment_episode"])]
            if ep["original_episode"] != row["original_episode"] or not (
                0 <= row["start_frame"] < row["action_end_exclusive"] <= ep["length"]
                and row["action_end_exclusive"] == row["start_frame"] + 50
            ):
                raise ValueError("Sample manifest disagrees with episode boundaries")
        self.prompts = {
            ep: json.loads((self.root / f"instructions/episode{ep}.json").read_text())["seen"][0]
            for ep in {row["segment_episode"] for row in self.samples}
        }

    def __len__(self):
        return len(self.samples)

    def read(self, index, *, images=True):
        row = self.samples[index]
        ep, start, end = row["segment_episode"], row["start_frame"], row["action_end_exclusive"]
        with h5py.File(self.root / f"data/episode{ep}.hdf5", "r") as stream:
            if end > len(stream["frame_index"]) or not stream["valid_sample_start"][start]:
                raise ValueError("Invalid real action chunk boundary")
            state = np.asarray(stream["observation/state"][start], dtype=np.float32)
            actions = np.asarray(stream["joint_action/vector"][start:end], dtype=np.float32)
            if state.shape != (7,) or actions.shape != (50, 7):
                raise ValueError("Expected real state [7] and actions [50, 7]")
            if not np.isfinite(state).all() or not np.isfinite(actions).all():
                raise ValueError("Nonfinite real sample")
            if self.mapping is not None:
                state = self.mapping.forward(state, kind="state")
                actions = self.mapping.forward(actions, kind="action")
            sample = {"state": state, "actions": actions}
            if images:
                for key, source in (("image", "head_camera"), ("wrist_image", "wrist_camera")):
                    sample[key] = np.array(
                        Image.open(io.BytesIO(bytes(stream[f"observation/{source}/rgb"][start]))).convert("RGB")
                    )
                sample["prompt"] = self.prompts[ep]
            return sample

    def __getitem__(self, index):
        return self.read(index)


class SimDataset:
    """Split simulation episodes; optionally retain tails padded by underlying LeRobot."""

    def __init__(self, dataset, metadata, config):
        self.dataset = dataset
        self.original_episodes = split_groups(metadata.episodes.keys(), config)
        self.indices = []
        offset = 0
        for ep, info in sorted(metadata.episodes.items()):
            length = info["length"]
            if ep in self.original_episodes:
                self.indices.extend(range(offset, offset + (length if config.sim_pad_tail else max(0, length - 49))))
            offset += length
        if not self.indices:
            raise ValueError("No full simulation chunks in selected split")
        self.tasks = metadata.tasks

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample = self.dataset[self.indices[index]]
        return {key: sample[key] for key in ("image", "wrist_image", "state", "actions")} | {
            "prompt": self.tasks[int(sample["task_index"])]
        }


class MixtureDataset:
    def __init__(self, sim, real):
        self.sim, self.real = sim, real

    def __len__(self):
        return len(self.sim) + len(self.real)

    def __getitem__(self, index):
        return self.sim[index] if index < len(self.sim) else self.real[index - len(self.sim)]


class MixtureSampler(torch.utils.data.Sampler):
    """Draw a reproducible global weighted stream, then shard positions across DDP ranks.

    Sampling is with replacement, so repeated source examples are intentional. Each
    iterator advances the epoch, including the unified loader's internal restarts.
    """

    def __init__(self, sim_size, real_size, config, *, seed=0, rank=0, world_size=1, local_batch_size=1):
        if min(sim_size, real_size, world_size, local_batch_size) < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid mixture sampler sizes or rank")
        self.sim_size, self.real_size = sim_size, real_size
        self.config, self.seed, self.rank, self.world_size = config, seed, rank, world_size
        block = world_size * local_batch_size
        self.total = max(block, math.ceil(config.epoch_samples / block) * block)
        self.epoch = 0

    def __len__(self):
        return self.total // self.world_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        real = torch.rand(self.total, generator=generator) < self.config.real_fraction
        sim_indices = torch.randint(self.sim_size, (self.total,), generator=generator)
        real_indices = torch.randint(self.real_size, (self.total,), generator=generator) + self.sim_size
        indices = torch.where(real, real_indices, sim_indices)
        return iter(indices[self.rank :: self.world_size].tolist())


def provenance(config, sim_root):
    """Bind normalization to mapping, source metadata, split and mixture probability."""
    root = _resolve_real_root(config)
    sim_root = pathlib.Path(sim_root)
    if (sim_root / "INCOMPLETE").exists():
        raise ValueError("Simulation export is INCOMPLETE")
    files = [
        pathlib.Path(config.mapping_path),
        root / "collection_manifest.json",
        root / "training_samples.csv",
        root / "validation_report.json",
        sim_root / "meta/info.json",
        sim_root / "meta/episodes.jsonl",
    ]
    identity = dataclasses.asdict(dataclasses.replace(config, split="train"))
    # Historical datasets remain byte-compatible; new exports bind semantics and file hashes.
    export_manifest = sim_root / "meta/dataset_provenance.json"
    if export_manifest.exists():
        files.append(export_manifest)
        files.append(sim_root / "meta/tasks.jsonl")
    # Preserve provenance equality for existing historical configurations.
    if not config.sim_pad_tail:
        identity.pop("sim_pad_tail")
    if config.real_selection_path is None:
        identity.pop("real_selection_path")
    else:
        selection_path = pathlib.Path(config.real_selection_path).resolve()
        files.append(selection_path)
        identity["real_selection_path"] = str(selection_path)
    identity["mapping_path"] = str(pathlib.Path(config.mapping_path).resolve())
    identity["real_root"] = str(root.resolve())
    identity["file_sha256"] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    identity["action_horizon"] = 50
    identity["action_representation"] = "canonical_absolute_then_delta_first_six"
    return identity


def episode_frame_indices(episodes, selected):
    """Global frame indices for complete original episodes, including their tails."""
    selected = set(selected)
    if not selected or not selected.issubset(episodes):
        raise ValueError("Selected training episodes must be nonempty and present in metadata")
    indices, offset = [], 0
    for ep, info in sorted(episodes.items()):
        if ep in selected:
            indices.extend(range(offset, offset + info["length"]))
        offset += info["length"]
    return indices
