import pytest

from openpi import transforms
from openpi.policies import droid_policy
from openpi.training import config as _config
from openpi.training.misc import roboarena_config


@pytest.mark.parametrize("name", [preset.name for preset in roboarena_config.get_roboarena_configs()])
def test_roboarena_droid_inputs(name):
    config = _config.get_config(name)
    group = config.data.data_transforms(config.model)
    inputs = transforms.compose(group.inputs)(droid_policy.make_droid_example())

    observation, _ = config.model.inputs_spec()
    assert inputs["image"].keys() == observation.images.keys()
    assert inputs["image_mask"].keys() == observation.image_masks.keys()
    assert inputs["state"].shape == observation.state.shape[1:]
