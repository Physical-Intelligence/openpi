# This regression test directly exercises the pinned LeRobot override points.
# ruff: noqa: SLF001

from types import SimpleNamespace

import datasets
import torch

from openpi.training.data_loader import ColumnCompatibleHfDataset
from openpi.training.data_loader import CompatibleLeRobotDataset


def test_column_queries_preserve_action_padding_and_video_timestamps():
    reader = CompatibleLeRobotDataset.__new__(CompatibleLeRobotDataset)
    reader.hf_dataset = datasets.Dataset.from_dict(
        {"actions": [[1.0, 2.0], [3.0, 4.0]], "timestamp": [0.0, 0.1]}
    ).with_format("torch")
    reader.meta = SimpleNamespace(video_keys=["camera"])
    result = reader._query_hf_dataset({"actions": [0, 1, 1], "camera": [0, 1]})
    assert set(result) == {"actions"}
    torch.testing.assert_close(result["actions"], torch.tensor([[1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]))
    timestamps = reader._get_query_timestamps(0.5, {"camera": [0, 1, 1]})
    torch.testing.assert_close(torch.tensor(timestamps["camera"]), torch.tensor([0.0, 0.1, 0.1]))
    assert reader._get_query_timestamps(0.5) == {"camera": [0.5]}


def test_numeric_column_queries_do_not_decode_unrelated_images():
    source = datasets.Dataset.from_dict({"timestamp": [0.0, 0.1], "image": ["unused", "unused"]})
    dataset = ColumnCompatibleHfDataset(source.data)

    def transform(batch):
        assert "image" not in batch, "Numeric query unexpectedly decoded camera data"
        return {key: [torch.tensor(value) for value in values] for key, values in batch.items()}

    dataset.set_transform(transform)
    torch.testing.assert_close(torch.stack(dataset["timestamp"]), torch.tensor([0.0, 0.1]))
    reader = CompatibleLeRobotDataset.__new__(CompatibleLeRobotDataset)
    reader.hf_dataset = dataset
    reader.meta = SimpleNamespace(video_keys=[])
    torch.testing.assert_close(reader._query_hf_dataset({"timestamp": [1, 1]})["timestamp"], torch.tensor([0.1, 0.1]))
