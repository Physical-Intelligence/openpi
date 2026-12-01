import numpy as np

import openpi.shared.normalize as normalize


def test_normalize_update():
    arr = np.arange(12).reshape(4, 3)  # 4 vectors of length 3

    stats = normalize.RunningStats()
    for i in range(len(arr)):
        stats.update(arr[i : i + 1])  # Update with one vector at a time
    results = stats.get_statistics()

    assert np.allclose(results.mean, np.mean(arr, axis=0))
    assert np.allclose(results.std, np.std(arr, axis=0))


def test_serialize_deserialize():
    stats = normalize.RunningStats()
    stats.update(np.arange(12).reshape(4, 3))  # 4 vectors of length 3

    norm_stats = {"test": stats.get_statistics()}
    norm_stats2 = normalize.deserialize_json(normalize.serialize_json(norm_stats))
    assert np.allclose(norm_stats["test"].mean, norm_stats2["test"].mean)
    assert np.allclose(norm_stats["test"].std, norm_stats2["test"].std)


def test_multiple_batch_dimensions():
    # Test with multiple batch dimensions: (2, 3, 4) where 4 is vector dimension
    batch_shape = (2, 3, 4)
    arr = np.random.rand(*batch_shape)

    stats = normalize.RunningStats()
    stats.update(arr)  # Should handle (2, 3, 4) -> reshape to (6, 4)
    results = stats.get_statistics()

    # Flatten batch dimensions and compute expected stats
    flattened = arr.reshape(-1, arr.shape[-1])  # (6, 4)
    expected_mean = np.mean(flattened, axis=0)
    expected_std = np.std(flattened, axis=0)

    assert np.allclose(results.mean, expected_mean)
    assert np.allclose(results.std, expected_std)


def test_merge_preserves_low_bin_counts_and_quantiles():
    # The smaller shard has a different range. Most samples occupy its lowest bin.
    values = np.repeat([0.0, 1.0, 2.0], [30, 2, 128])
    samples = np.column_stack([values, np.full_like(values, 3.0)])
    merged = normalize.RunningStats()
    for shard in np.split(samples, [32]):
        partial = normalize.RunningStats()
        partial.update(shard)
        merged.merge(partial)

    stats = merged.get_statistics()
    np.testing.assert_allclose(stats.mean, samples.mean(axis=0))
    np.testing.assert_allclose(stats.std, samples.std(axis=0))
    np.testing.assert_allclose(stats.q01, [0.0, 3.0], atol=5e-4, rtol=0)
    np.testing.assert_allclose(stats.q99, [2.0, 3.0], atol=5e-4, rtol=0)
    for histogram in merged._histograms:  # noqa: SLF001
        assert histogram.sum() == len(samples)


def test_range_growth_preserves_counts_before_and_after_merge():
    # The first bin contains 30 zeros. Both limits grow over successive updates.
    values = np.repeat([0.0, 1.0, 2.0, -1.0], [30, 2, 128, 1])
    data = np.column_stack((values, np.full_like(values, 3.0)))
    worker = normalize.RunningStats()
    for batch in np.split(data, [32, 160]):
        worker.update(batch)
    total = normalize.RunningStats()
    total.merge(worker)
    total.merge(worker)
    for accumulator, count in ((worker, len(data)), (total, 2 * len(data))):
        assert all(hist.sum() == count for hist in accumulator._histograms)  # noqa: SLF001
        stats = accumulator.get_statistics()
        np.testing.assert_allclose(stats.q01, [0.0, 3.0], atol=7e-4, rtol=0)
        np.testing.assert_allclose(stats.q99, [2.0, 3.0], atol=7e-4, rtol=0)
