import dataclasses
import json
import pathlib

import av
import datasets
from lerobot.common.datasets import utils as lerobot_utils
import numpy as np
import packaging.version
import pandas as pd
import PIL.Image
import pyarrow.parquet as pq
import pytest

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import lerobot_v3_dataset as _v3

FPS = 10
IMAGE_SIZE = 16
# Episode lengths; episode 0 sits alone in data file 0, episodes 1 and 2 share data file 1. All episodes share one
# video file, so episodes 1 and 2 start part way into it.
EPISODE_LENGTHS = (5, 3, 4)
EPISODE_DATA_FILES = (0, 1, 1)
EPISODE_TASKS = (0, 1, 0)
TASKS = ("pick up the cube", "place the cube")

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": [2], "names": None},
    "action": {"dtype": "float32", "shape": [2], "names": None},
    "observation.images.top": {
        "dtype": "video",
        "shape": [IMAGE_SIZE, IMAGE_SIZE, 3],
        "names": ["height", "width", "channels"],
    },
    "observation.images.wrist": {
        "dtype": "image",
        "shape": [IMAGE_SIZE, IMAGE_SIZE, 3],
        "names": ["height", "width", "channels"],
    },
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "frame_index": {"dtype": "int64", "shape": [1], "names": None},
    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "index": {"dtype": "int64", "shape": [1], "names": None},
    "task_index": {"dtype": "int64", "shape": [1], "names": None},
}


def _gray(index: int) -> int:
    """Pixel value that identifies a frame, far enough apart to survive lossy video encoding."""
    return 20 * index


def _write_video(path: pathlib.Path, num_frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width = stream.height = IMAGE_SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0"}
        for i in range(num_frames):
            image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), _gray(i), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())


def _as_written_by_datasets_4(path: pathlib.Path) -> None:
    """Rewrites the embedded feature metadata the way `datasets>=4` (used by recent LeRobot) writes it.

    `datasets>=4` calls sequences "List", a type the `datasets` version openpi installs can't parse.
    """
    table = pq.read_table(path)
    metadata = json.loads(table.schema.metadata[b"huggingface"])
    for feature in metadata["info"]["features"].values():
        if feature["_type"] == "Sequence":
            feature["_type"] = "List"
    pq.write_table(table.replace_schema_metadata({b"huggingface": json.dumps(metadata).encode()}), path)


def _write_v3_dataset(root: pathlib.Path) -> None:
    """Writes a small dataset in the LeRobot v3.0 layout."""
    total_frames = sum(EPISODE_LENGTHS)
    rows_per_file: dict[int, list[dict]] = {}
    episodes = []
    start = 0
    for ep, (length, data_file, task) in enumerate(
        zip(EPISODE_LENGTHS, EPISODE_DATA_FILES, EPISODE_TASKS, strict=True)
    ):
        for frame in range(length):
            index = start + frame
            rows_per_file.setdefault(data_file, []).append(
                {
                    "observation.state": [float(index), float(ep)],
                    "action": [10.0 * index, -10.0 * index],
                    "observation.images.wrist": PIL.Image.fromarray(
                        np.full((IMAGE_SIZE, IMAGE_SIZE, 3), _gray(index), dtype=np.uint8)
                    ),
                    "timestamp": frame / FPS,
                    "frame_index": frame,
                    "episode_index": ep,
                    "index": index,
                    "task_index": task,
                }
            )
        episodes.append(
            {
                "episode_index": ep,
                "tasks": [TASKS[task]],
                "length": length,
                "data/chunk_index": 0,
                "data/file_index": data_file,
                "dataset_from_index": start,
                "dataset_to_index": start + length,
                "videos/observation.images.top/chunk_index": 0,
                "videos/observation.images.top/file_index": 0,
                "videos/observation.images.top/from_timestamp": start / FPS,
                "videos/observation.images.top/to_timestamp": (start + length) / FPS,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "stats/action/mean": [0.0, 0.0],
            }
        )
        start += length

    info = {
        "codebase_version": "v3.0",
        "robot_type": "test",
        "total_episodes": len(EPISODE_LENGTHS),
        "total_frames": total_frames,
        "total_tasks": len(TASKS),
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{len(EPISODE_LENGTHS)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": FEATURES,
    }
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info))
    pd.DataFrame({"task_index": range(len(TASKS))}, index=list(TASKS)).to_parquet(root / "meta/tasks.parquet")
    pd.DataFrame(episodes).to_parquet(root / "meta/episodes/chunk-000/file-000.parquet")

    hf_features = lerobot_utils.get_hf_features_from_features(lerobot_utils.load_info(root)["features"])
    for data_file, rows in rows_per_file.items():
        path = root / f"data/chunk-000/file-{data_file:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = {key: [row[key] for row in rows] for key in hf_features}
        datasets.Dataset.from_dict(columns, features=hf_features).to_parquet(path)
        _as_written_by_datasets_4(path)

    _write_video(root / "videos/observation.images.top/chunk-000/file-000.mp4", total_frames)


@pytest.fixture
def v3_root(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "org/v3_dataset"
    _write_v3_dataset(root)
    return root


def _dataset(root: pathlib.Path, horizon: int = 3) -> _v3.LeRobotV3Dataset:
    meta = _v3.LeRobotV3DatasetMetadata("org/v3_dataset", root=root)
    return _v3.LeRobotV3Dataset(
        meta,
        delta_timestamps={"action": [t / FPS for t in range(horizon)]},
        video_backend="pyav",
        download=False,
    )


def test_is_v3_dataset_reads_local_version(v3_root: pathlib.Path, tmp_path: pathlib.Path):
    assert _v3.is_v3_dataset("org/v3_dataset", root=v3_root)

    v2_root = tmp_path / "org/v2_dataset"
    (v2_root / "meta").mkdir(parents=True)
    (v2_root / "meta/info.json").write_text(json.dumps({"codebase_version": "v2.1"}))
    assert not _v3.is_v3_dataset("org/v2_dataset", root=v2_root)


@pytest.mark.parametrize(
    ("hub_versions", "expected"),
    [(["v2.1", "v3.0"], False), (["v3.0"], True), (["v2.0"], False), ([], False)],
)
def test_is_v3_dataset_reads_hub_tags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, hub_versions: list[str], *, expected: bool
):
    monkeypatch.setattr(
        _v3.lerobot_utils, "get_repo_versions", lambda _: [packaging.version.parse(v) for v in hub_versions]
    )
    assert _v3.is_v3_dataset("org/remote", root=tmp_path / "missing") == expected


def test_metadata(v3_root: pathlib.Path):
    meta = _v3.LeRobotV3DatasetMetadata("org/v3_dataset", root=v3_root)

    assert meta.fps == FPS
    assert meta.tasks == dict(enumerate(TASKS))
    assert meta.video_keys == ["observation.images.top"]
    assert meta.camera_keys == ["observation.images.top", "observation.images.wrist"]
    assert [p.name for p in meta.data_paths()] == ["file-000.parquet", "file-001.parquet"]
    assert meta.video_from_timestamp(2, "observation.images.top") == pytest.approx(0.8)


def test_items_match_pinned_lerobot_format(v3_root: pathlib.Path):
    dataset = _dataset(v3_root)
    assert len(dataset) == sum(EPISODE_LENGTHS)

    # Index 6 is frame 1 of episode 1, which lives in the second data file and starts 0.5 s into the video.
    item = dataset[6]
    assert int(item["episode_index"]) == 1
    assert int(item["frame_index"]) == 1
    assert item["observation.state"].tolist() == [6.0, 1.0]
    assert item["task"] == TASKS[1]

    for key in ("observation.images.top", "observation.images.wrist"):
        image = item[key]
        assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
        assert image.dtype.is_floating_point
        assert float(image.mean()) * 255 == pytest.approx(_gray(6), abs=3), key


def test_action_chunks_pad_at_episode_end(v3_root: pathlib.Path):
    dataset = _dataset(v3_root, horizon=3)

    # Last frame of episode 0 (indices 0..4): the chunk repeats it and marks the steps past the end as padding.
    item = dataset[4]
    assert item["action"].shape == (3, 2)
    assert item["action"][:, 0].tolist() == [40.0, 40.0, 40.0]
    assert item["action_is_pad"].tolist() == [False, True, True]

    # First frame of episode 2 (indices 8..11) reads only from its own episode.
    item = dataset[8]
    assert item["action"][:, 0].tolist() == [80.0, 90.0, 100.0]
    assert item["action_is_pad"].tolist() == [False, False, False]


def test_rejects_video_delta_timestamps(v3_root: pathlib.Path):
    meta = _v3.LeRobotV3DatasetMetadata("org/v3_dataset", root=v3_root)
    with pytest.raises(ValueError, match="video"):
        _v3.LeRobotV3Dataset(meta, delta_timestamps={"observation.images.top": [0.0, 0.1]}, download=False)


def test_rejects_frame_count_mismatch(v3_root: pathlib.Path):
    info = json.loads((v3_root / "meta/info.json").read_text())
    info["total_frames"] += 1
    (v3_root / "meta/info.json").write_text(json.dumps(info))

    with pytest.raises(ValueError, match="frames"):
        _dataset(v3_root)


def test_create_torch_dataset_reads_v3(v3_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(_v3.lerobot_constants, "HF_LEROBOT_HOME", v3_root.parent.parent)
    monkeypatch.setattr(_v3.lerobot_video_utils, "get_safe_default_codec", lambda: "pyav")
    data_config = dataclasses.replace(
        _config.DataConfig(), repo_id="org/v3_dataset", action_sequence_keys=("action",), prompt_from_task=True
    )
    model_config = pi0_config.Pi0Config(action_horizon=4)

    dataset = _data_loader.create_torch_dataset(data_config, model_config.action_horizon, model_config)

    item = dataset[9]
    assert item["prompt"] == TASKS[0]
    assert item["action"].shape == (4, 2)
    assert item["action_is_pad"].tolist() == [False, False, False, True]
