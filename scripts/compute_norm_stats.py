"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

from collections.abc import Sequence
import multiprocessing as mp

import numpy as np
import torch
import tqdm
import tyro

import openpi.models.model as _model
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def _partition_indices(
    dataset_size: int, batch_size: int, max_frames: int | None, num_processes: int
) -> list[Sequence[int]]:
    """Select complete batches once so every process count scans the same samples."""
    selected_size = dataset_size if max_frames is None else min(dataset_size, max_frames)
    num_batches = selected_size // batch_size
    if num_batches < 1:
        raise ValueError("Not enough frames to compute one batch of statistics.")

    num_samples = num_batches * batch_size
    if selected_size < dataset_size:
        generator = torch.Generator().manual_seed(0)
        indices = torch.randperm(dataset_size, generator=generator)[:num_samples].tolist()
    else:
        indices = range(num_samples)

    num_shards = min(num_processes, num_batches)
    boundaries = [rank * num_batches // num_shards * batch_size for rank in range(num_shards + 1)]
    return [indices[start:stop] for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)]


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
    skip_video_decoding: bool = False,
    indices: Sequence[int] | None = None,
) -> tuple[_data_loader.Dataset, int]:
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(
        data_config, action_horizon, model_config, skip_video_decoding=skip_video_decoding
    )
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
    )
    if indices is None:
        indices = _partition_indices(len(dataset), batch_size, max_frames, 1)[0]
    num_batches = len(indices) // batch_size
    data_loader = _data_loader.TorchDataLoader(
        torch.utils.data.Subset(dataset, indices),
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        # NOTE: this length is currently hard-coded for DROID.
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def _compute_stats(loader, num_batches: int, rank: int | None = None):
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    description = "Computing stats" if rank is None else f"Worker {rank}"
    for batch in tqdm.tqdm(loader, total=num_batches, desc=description, position=rank):
        for key, accumulator in stats.items():
            accumulator.update(np.asarray(batch[key]))
    return stats


def _compute_worker(config_name: str, indices: Sequence[int], skip_video_decoding: bool, rank: int):
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    # Pool workers cannot spawn child DataLoader processes.
    loader, num_batches = create_torch_dataloader(
        data_config,
        config.model.action_horizon,
        config.batch_size,
        config.model,
        num_workers=0,
        indices=indices,
        skip_video_decoding=skip_video_decoding,
    )
    return _compute_stats(loader, num_batches, rank)


def main(
    config_name: str,
    max_frames: int | None = None,
    num_processes: int = 1,
    skip_video_decoding: bool = False,
):
    if num_processes < 1:
        raise ValueError("num_processes must be at least 1.")

    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
        stats = _compute_stats(data_loader, num_batches)
    elif num_processes == 1:
        data_loader, num_batches = create_torch_dataloader(
            data_config,
            config.model.action_horizon,
            config.batch_size,
            config.model,
            config.num_workers,
            max_frames,
            skip_video_decoding=skip_video_decoding,
        )
        stats = _compute_stats(data_loader, num_batches)
    else:
        dataset = _data_loader.create_torch_dataset(
            data_config, config.model.action_horizon, config.model, skip_video_decoding=skip_video_decoding
        )
        shards = _partition_indices(len(dataset), config.batch_size, max_frames, num_processes)
        del dataset  # Each worker opens its own dataset.
        args = [(config_name, indices, skip_video_decoding, rank) for rank, indices in enumerate(shards)]
        stats = {key: normalize.RunningStats() for key in ("state", "actions")}
        with mp.get_context("spawn").Pool(len(shards)) as pool:
            for shard_stats in pool.starmap(_compute_worker, args):
                for key, accumulator in stats.items():
                    accumulator.merge(shard_stats[key])

    norm_stats = {key: accumulator.get_statistics() for key, accumulator in stats.items()}

    output_path = config.assets_dirs / data_config.repo_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    tyro.cli(main)
