import numpy as np
import pytest

from openpi.training import droid_rlds_dataset


def test_episode_filter_matches_half_open_ranges():
    tf = pytest.importorskip("tensorflow")
    ranges = {
        "a": [[0, 2], [4, 6], [6, 7]],
        "b": [[5, 8], [1, 3], [2, 6], [8, 8]],
        "empty": [],
    }
    keep = droid_rlds_dataset._make_episode_filter(ranges)  # noqa: SLF001

    # The loader looks up one episode at a time while tracing a trajectory transform.
    @tf.function(input_signature=[tf.TensorSpec([], tf.string), tf.TensorSpec([], tf.int32)])
    def mask(key, length):
        return keep(key, tf.range(length))

    for key in [*ranges, "missing"]:
        for length in (0, 5, 10):
            expected = np.zeros(length, dtype=bool)
            for start, end in ranges.get(key, []):
                expected[start:end] = True
            np.testing.assert_array_equal(mask(key, length).numpy(), expected)


def test_episode_filter_does_not_expand_long_intervals():
    tf = pytest.importorskip("tensorflow")
    keep = droid_rlds_dataset._make_episode_filter({"episode": [[1, 100_000_000]]})  # noqa: SLF001
    steps = tf.constant([0, 1, 99_999_999, 100_000_000])
    np.testing.assert_array_equal(keep(tf.constant("episode"), steps), [False, True, True, False])


@pytest.mark.parametrize("ranges", [{}, {"a": []}, {"a": [[2, 2]]}])
def test_episode_filter_rejects_empty_index(ranges):
    pytest.importorskip("tensorflow")
    with pytest.raises(ValueError, match="no frames"):
        droid_rlds_dataset._make_episode_filter(ranges)  # noqa: SLF001
