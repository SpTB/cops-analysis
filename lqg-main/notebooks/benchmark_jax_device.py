"""Small matched JAX benchmark for comparing the Windows CPU and WSL GPU envs."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp


def synchronize(value):
    return jax.block_until_ready(value)


def benchmark(dtype, size, repeats):
    key = jax.random.key(2026)
    x = jax.random.normal(key, (size, size), dtype=dtype)

    @jax.jit
    def workload(a):
        # Dense linear algebra plus nonlinear reductions approximates the mix
        # of compiled arithmetic used by the recovery likelihood.
        product = a @ a.T
        return jnp.sum(jax.nn.softplus(product))

    compile_start = time.perf_counter()
    value = synchronize(workload(x))
    compile_and_first = time.perf_counter() - compile_start
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        value = synchronize(workload(x))
        timings.append(time.perf_counter() - started)
    return {
        "dtype": str(dtype),
        "size": size,
        "compile_and_first_sec": compile_and_first,
        "median_steady_sec": float(jnp.median(jnp.asarray(timings))),
        "result": float(value),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "platform": platform.platform(),
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "benchmarks": [
            benchmark(jnp.float32, args.size, args.repeats),
            benchmark(jnp.float64, args.size, args.repeats),
        ],
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
