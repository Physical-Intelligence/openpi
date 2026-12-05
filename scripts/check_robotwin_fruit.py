"""Check the converted dataset and the JAX π0.5 config without training."""
import os
import numpy as np

try:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
except ModuleNotFoundError:
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from openpi.training import config as config_lib
from openpi.training import data_loader

repo = os.environ.get("OPENPI_DATASET_REPO", "robotwin_fruit_panthera")
train_config_name = os.environ.get("OPENPI_TRAIN_CONFIG", "pi05_robotwin_fruit")
meta = LeRobotDatasetMetadata(repo)
print("dataset", repo, "episodes", meta.total_episodes, "frames", meta.total_frames, "fps", meta.fps)
print("features", sorted(meta.features))
config = config_lib.get_config(train_config_name)
print("model", config.model.action_dim, config.model.action_horizon, "batch", config.batch_size)
loader = data_loader.create_data_loader(config, framework="jax", shuffle=False, num_batches=1, skip_norm_stats=True)
observation, actions = next(iter(loader))
print("batch state", np.asarray(observation.state).shape, "actions", np.asarray(actions).shape)
