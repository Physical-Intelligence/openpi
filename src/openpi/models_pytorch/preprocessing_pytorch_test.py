from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from openpi.models_pytorch import preprocessing_pytorch


def _observation(image: torch.Tensor, key: str) -> SimpleNamespace:
    return SimpleNamespace(
        images={key: image},
        image_masks={},
        state=torch.zeros((image.shape[0], 4)),
        tokenized_prompt=None,
        tokenized_prompt_mask=None,
        token_ar_mask=None,
        token_loss_mask=None,
    )


@pytest.mark.parametrize("key", ["base_0_rgb", "left_wrist_0_rgb"])
def test_train_augmentation_is_sampled_per_example(key):
    # The JAX pipeline (model.preprocess_observation) draws an independent augmentation for every example in the
    # batch. Identical inputs must therefore come out different, not all with the same crop, rotation and color.
    torch.manual_seed(0)
    image = (torch.rand((1, 32, 32, 3)) * 2 - 1).expand(8, -1, -1, -1).contiguous()

    out = preprocessing_pytorch.preprocess_observation_pytorch(
        _observation(image, key), train=True, image_keys=(key,), image_resolution=(32, 32)
    ).images[key]

    assert out.shape == image.shape
    assert not any(torch.allclose(out[0], out[i]) for i in range(1, out.shape[0]))


def test_small_rotation_is_skipped_per_image():
    key = "base_0_rgb"
    images = torch.zeros(2, 20, 40, 3)
    angles = torch.tensor([0.505, 0.9])  # 0.05 and 4 degrees, on opposite sides of the cutoff.
    neutral = torch.tensor(0.5)
    with patch.object(torch, "rand", side_effect=[angles, neutral, neutral, neutral]):
        out = preprocessing_pytorch.preprocess_observation_pytorch(
            _observation(images, key), train=True, image_keys=(key,), image_resolution=(20, 40)
        ).images[key]

    torch.testing.assert_close(out[0], images[0])
    assert out[1, 0, 0, 0] < 0


def test_eval_leaves_images_unchanged():
    image = torch.rand((4, 32, 32, 3)) * 2 - 1
    out = preprocessing_pytorch.preprocess_observation_pytorch(
        _observation(image, "base_0_rgb"), train=False, image_keys=("base_0_rgb",), image_resolution=(32, 32)
    ).images["base_0_rgb"]
    torch.testing.assert_close(out, image, rtol=0, atol=0)
