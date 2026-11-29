import jax.numpy as jnp
import pytest

from openpi.shared import image_tools


def test_resize_with_pad_shapes():
    # Test case 1: Resize image with larger dimensions
    images = jnp.zeros((2, 10, 10, 3), dtype=jnp.uint8)  # Input images of shape (batch_size, height, width, channels)
    height = 20
    width = 20
    resized_images = image_tools.resize_with_pad(images, height, width)
    assert resized_images.shape == (2, height, width, 3)
    assert jnp.all(resized_images == 0)

    # Test case 2: Resize image with smaller dimensions
    images = jnp.zeros((3, 30, 30, 3), dtype=jnp.uint8)
    height = 15
    width = 15
    resized_images = image_tools.resize_with_pad(images, height, width)
    assert resized_images.shape == (3, height, width, 3)
    assert jnp.all(resized_images == 0)

    # Test case 3: Resize image with the same dimensions
    images = jnp.zeros((1, 50, 50, 3), dtype=jnp.uint8)
    height = 50
    width = 50
    resized_images = image_tools.resize_with_pad(images, height, width)
    assert resized_images.shape == (1, height, width, 3)
    assert jnp.all(resized_images == 0)

    # Test case 3: Resize image with odd-numbered padding
    images = jnp.zeros((1, 256, 320, 3), dtype=jnp.uint8)
    height = 60
    width = 80
    resized_images = image_tools.resize_with_pad(images, height, width)
    assert resized_images.shape == (1, height, width, 3)
    assert jnp.all(resized_images == 0)


@pytest.mark.parametrize("dtype", [jnp.uint8, jnp.float32])
def test_resize_with_pad_multiple_batch_dimensions(dtype):
    # Keep the batch and time axes separate and compare each frame to resizing it alone.
    images = jnp.arange(2 * 3 * 4 * 6 * 3).reshape(2, 3, 4, 6, 3).astype(jnp.uint8)
    if dtype == jnp.float32:
        images = images.astype(dtype) / 127.5 - 1

    resized = image_tools.resize_with_pad(images, 8, 8)
    expected = jnp.stack([jnp.stack([image_tools.resize_with_pad(frame, 8, 8) for frame in clip]) for clip in images])

    assert resized.shape == (2, 3, 8, 8, 3)
    assert resized.dtype == dtype
    assert jnp.allclose(resized, expected, atol=1e-6)
