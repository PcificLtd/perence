import json
from types import SimpleNamespace

import numpy as np
import pytest

from trillium.measure import check_chip, machine, relative_error, summary


def test_reject_wrong_accelerator_count_and_generation():
    dev = SimpleNamespace(device_kind="TPU v6e", platform="tpu", coords=(0, 0, 0))
    check_chip([dev])
    check_chip([SimpleNamespace(device_kind="TPU v6 lite", platform="tpu")])
    for devices in (
        [],
        [dev, dev],
        [SimpleNamespace(device_kind="TPU v5e", platform="tpu")],
        [SimpleNamespace(device_kind="CPU", platform="cpu")],
    ):
        with pytest.raises(RuntimeError, match="single v6e"):
            check_chip(devices)


def test_error_and_time_stats():
    assert relative_error(np.array([3, 4]), np.array([3, 4])) == 0
    assert relative_error(np.array([3, 4]), np.array([0, 0])) == 1
    with pytest.raises(ValueError):
        relative_error(np.array([1, 2]), np.array([np.nan, 2]))
    times = summary([0.001, 0.002, 0.010])
    assert times["median_ms"] == 2 and times["max_ms"] == 10
    assert times["n"] == 3
    with pytest.raises(ValueError):
        summary([])


def test_local_observation_does_not_imply_tpu_power():
    obs = machine()
    assert obs["host_cpus"] > 0 and obs["host_bytes"] > 0
    assert obs["power_w"] is None
    json.dumps(obs, allow_nan=False)


def test_metrics_call_runtime_reader_not_bound_method():
    from trillium.measure import metric_values

    metric = SimpleNamespace(data=lambda: [32.5])
    assert metric_values(metric) == [32.5]
    assert metric_values(SimpleNamespace(data=list)) == []


def test_metric_ids_follow_the_runtime():
    from trillium.measure import metric_snapshot

    reader = SimpleNamespace(
        list_supported_metrics=lambda: [
            "tensorcore_util",
            "hbm_util",
            "duty_cycle_pct",
            "tpu_throttle_score",
        ],
        get_metric=lambda key: SimpleNamespace(data=lambda: ["12.5"]),
    )
    snapshot = metric_snapshot(reader)
    assert snapshot == {k: [12.5] for k in reader.list_supported_metrics()}


def test_tiles_fit_both_buffers_and_include_current_choice():
    from trillium.kernels import tile_for
    from trillium.layout import Gemma
    from trillium.measure import candidates

    for rows in (1, 32, 64, 128, 256, 512, 1024):
        for full in (True, False):
            for n, k in Gemma().projections(full):
                tiles = candidates(rows, n, k)
                assert tile_for(rows, n, k) in tiles
                assert len(set(tiles)) == len(tiles) and len(tiles) >= 3
                for bm, bn, bk in tiles:
                    assert n % bn == k % bk == bn % 128 == bk % 128 == 0
                    assert bm % 32 == 0
                    assert (
                        2 * (bn * bk + bm * bk + 4 * bm * bn) + 4 * bm * bn
                        <= (52 if rows >= 512 else 14) * 1024**2
                    )
