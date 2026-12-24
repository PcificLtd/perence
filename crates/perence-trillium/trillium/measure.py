import argparse
import json
import os
import platform
import time
from pathlib import Path
from urllib.request import Request, urlopen

import jax
import jax.numpy as jnp
import numpy as np
import psutil
from safetensors.numpy import load_file

from .kernels import dense, tile_for
from .weights import FP8, Linear, dequantize, quantize


def check_chip(devices):
    if (
        len(devices) != 1
        or devices[0].platform != "tpu"
        or devices[0].device_kind not in ("TPU v6e", "TPU v6 lite")
    ):
        raise RuntimeError(f"expected a single v6e, found {devices}")


def machine():
    d = jax.devices()[0]
    details = {
        "host_cpus": os.cpu_count(),
        "host_bytes": psutil.virtual_memory().total,
        "os": platform.platform(),
        "jax": jax.__version__,
        "device": d.device_kind,
        "devices": jax.device_count(),
        "power_w": None,
    }
    if d.platform == "tpu":
        check_chip(jax.devices())
        details.update(
            topology="1x1",
            accelerator="v6e-1",
            hbm_limit=d.memory_stats()["bytes_limit"],
        )
        for item in ("zone", "machine-type", "cpu-platform"):
            req = Request(
                "http://metadata.google.internal/computeMetadata/v1/instance/" + item,
                headers={"Metadata-Flavor": "Google"},
            )
            with urlopen(req, timeout=3) as r:
                details[item] = r.read().decode().split("/")[-1]
    return details


def metric_values(metric):
    return np.asarray(metric.data(), dtype=float).tolist()


def telemetry():
    stats = {
        "cpu_times": psutil.cpu_times()._asdict(),
        "rss": psutil.Process().memory_info().rss,
        "host_available": psutil.virtual_memory().available,
        "time_ns": time.time_ns(),
    }
    d = jax.devices()[0]
    if d.platform == "tpu":
        from libtpu.sdk import tpumonitoring

        stats.update(d.memory_stats())
        stats.update(metric_snapshot(tpumonitoring))
    return stats


def metric_snapshot(reader):
    names = (
        "duty_cycle_pct",
        "hbm_util",
        "runtime_hbm_utilization",
        "tensorcore_util",
        "tpu_throttle_score",
        "power_w",
    )
    supported = set(reader.list_supported_metrics())
    stats = {}
    for metric in names:
        if metric in supported:
            try:
                stats[metric] = metric_values(reader.get_metric(metric))
            except (TypeError, ValueError, RuntimeError) as e:
                stats[metric] = {"error": str(e)}
    return stats


def relative_error(expected, actual):
    ref = np.asarray(expected, dtype=np.float64)
    trial = np.asarray(actual, dtype=np.float64)
    if trial.shape != ref.shape or not (
        np.isfinite(ref).all() and np.isfinite(trial).all()
    ):
        raise ValueError("nonfinite or incompatible result")
    return float(np.linalg.norm(trial - ref) / max(np.linalg.norm(ref), 1e-30))


def summary(times):
    if not times:
        raise ValueError("empty timings")
    values = np.array(times, dtype=float) * 1000
    return {
        "n": len(times),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(values.max()),
        "mean_ms": float(values.mean()),
    }


def candidates(rows, n, k):
    bm, _, _ = tile_for(rows, n, k)
    output = (
        256,
        512,
        768,
        896,
        1024,
        1280,
        1536,
        1792,
        2048,
        2688,
        3072,
        3584,
        4096,
        5376,
    )
    inner = (256, 512, 768, 896, 1024, 1536, 1792, 2048, 2688, 3072, 3584, 4096, 5376)
    limit = 14
    if bm >= 512:
        limit = 52
        inner += (8192, 16384, 21504)
    return [
        (bm, bn, bk)
        for bn in output
        for bk in inner
        if n % bn == 0
        and k % bk == 0
        and 2 * (bn * bk + bm * bk + 4 * bm * bn) + 4 * bm * bn <= limit * 1024**2
    ]


def microbench(args):
    check_chip(jax.devices())
    args.out.mkdir(parents=True, exist_ok=False)
    host = machine()
    rng = np.random.default_rng(20261224)
    for index, op in [
        (0, "qkv"),
        (0, "out"),
        (5, "qkv"),
        (5, "out"),
        (0, "up"),
        (0, "down"),
    ]:
        layer = load_file(args.packed / f"layer-{index:02d}.safetensors")
        weight = Linear(layer[op].view(FP8), layer[op + "_scale"])
        n, k = weight.data.shape
        sample = np.linspace(0, n - 1, 256, dtype=np.int32)
        ref_w = dequantize(Linear(weight.data[sample], weight.scale[sample]))
        dev = jax.device_put(weight)
        for rows in args.rows:
            x = jnp.asarray(
                rng.standard_normal((rows, k), dtype=np.float32), jnp.bfloat16
            )
            ref_x = np.asarray(x).astype(np.float32)
            jobs = (
                [("pallas", tile) for tile in candidates(rows, n, k)]
                if args.sweep
                else [(mode, None) for mode in args.modes]
            )
            for mode, tile in jobs:
                reference = (
                    ref_x if mode == "mixed" else dequantize(quantize(ref_x))
                ) @ ref_w.T
                start = time.perf_counter()
                name = f"layer{index}-{op}-{rows}-{mode}"
                if tile:
                    name += "-" + "x".join(map(str, tile))
                row = {
                    "name": name,
                    "tile": tile,
                    "rows": rows,
                    "width": n,
                    "k": k,
                    "host": host,
                }
                try:
                    lowered = jax.jit(
                        lambda x, w, mode=mode, tile=tile: dense(x, w, mode, tile=tile)
                    ).lower(x, dev)
                    compiled = lowered.compile()
                    row["compile_s"] = time.perf_counter() - start
                    if args.dump:
                        (args.out / (name + ".hlo")).write_text(compiled.as_text())
                        (args.out / (name + ".mlir")).write_text(lowered.as_text())
                    y = np.asarray(compiled(x, dev)).astype(np.float32)
                    row["error"] = relative_error(reference, y[:, sample])
                    row["scratch"] = compiled.memory_analysis().temp_size_in_bytes
                    for _ in range(3):
                        compiled(x, dev).block_until_ready()
                    row["before"] = telemetry()
                    times = []
                    for _ in range(args.repeat):
                        start = time.perf_counter_ns()
                        for _ in range(args.queue):
                            out = compiled(x, dev)
                        out.block_until_ready()
                        times.append(
                            (time.perf_counter_ns() - start) / (args.queue * 1e9)
                        )
                    row["after"] = telemetry()
                    row.update(
                        summary(times),
                        elapsed_s=times,
                        queue=args.queue,
                        weight_gbps=n * k / float(np.median(times)) / 1e9,
                    )
                except (ValueError, RuntimeError, NotImplementedError) as e:
                    row["failure"] = str(e)
                with (args.out / "results.jsonl").open("a") as f:
                    print(json.dumps(row, allow_nan=False), file=f)
                print(
                    name,
                    row.get("weight_gbps"),
                    row.get("error"),
                    row.get("failure", "")[:300],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("packed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 32, 128, 512])
    parser.add_argument("--modes", nargs="+", default=["pallas", "xla", "mixed"])
    parser.add_argument("--repeat", type=int, default=12)
    parser.add_argument("--queue", type=int, default=16)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--dump", action="store_true")
    microbench(parser.parse_args())
