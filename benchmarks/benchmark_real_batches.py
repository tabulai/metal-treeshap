#!/usr/bin/env python3
"""Time warmed XGBoost and both Metal SHAP implementations on held-out batches.

Run with the local Metal wheel and the desired XGBoost build on PYTHONPATH.
--xgboost-source records the source revision, it does not select the binary.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn import datasets

from benchmark_mac import MODEL_GRID, _encode_numeric, _hash_arrays, _sha256_path, fetch
from benchmark_quadrature import PAIRS, TOLERANCE, environment, errors, model_info
from metal_treeshap import MetalTreeExplainer

SOURCES = {
    "adult": "OpenML 179, Adult v1, ordinal category codes, missing values retained",
    "cal_housing": "scikit-learn California housing",
    "covtype": "scikit-learn forest cover type",
    "fashion_mnist": "OpenML 40996, Fashion-MNIST v1",
}
HOLDOUT = 10_000
BATCHES = [2**k for k in range(14)] + [HOLDOUT]
ENGINES = ("cpu", "treeshap", "quadrature")


def split(name, seed):
    if name == "adult":
        frame, labels = datasets.fetch_openml(data_id=179, return_X_y=True)
        if not labels.isin(["<=50K", ">50K"]).all():
            raise ValueError("Unexpected Adult income label")
        x, y, objective = _encode_numeric(frame), labels == ">50K", "binary:logistic"
    elif name == "fashion_mnist":
        x, y = datasets.fetch_openml(data_id=40996, return_X_y=True)
        objective = "multi:softmax"
    else:
        x, y, objective = fetch(name)
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    # The split stays fixed if a smaller batch grid is requested. Both model
    # sizes get the same training set and nested prefixes of the same holdout.
    idx = np.random.default_rng(seed).permutation(len(x))
    train, test = idx[HOLDOUT:], idx[:HOLDOUT]
    return x[train], y[train], x[test], objective, _hash_arrays(x, y)


def measure_batch(booster, models, x, nthread, warmup, rounds, rng):
    start = time.perf_counter()
    matrix = xgb.DMatrix(x, nthread=nthread)
    dmatrix_s = time.perf_counter() - start
    margin = booster.predict(matrix, output_margin=True)
    run = {"cpu": partial(booster.predict, matrix, pred_contribs=True)}
    run.update({key: partial(model.shap_values, x) for key, model in models.items()})
    for _ in range(warmup):
        for fn in run.values():
            fn()

    # Every six rounds each engine appears in every position twice. Retain
    # the outputs until all calls finish so deallocation stays outside timers.
    order = []
    for _ in range(rounds // 6):
        block = list(itertools.permutations(ENGINES))
        rng.shuffle(block)
        order.extend(block)
    samples = {key: [] for key in ENGINES}
    max_errors = {}
    for permutation in order:
        output = {}
        for key in permutation:
            fn = run[key]
            start = time.perf_counter_ns()
            output[key] = fn()
            samples[key].append((time.perf_counter_ns() - start) * 1e-9)
        # Bound extra memory for float64 differences on 784-feature, 10-class data.
        chunk = max(1, 2**20 // (output["cpu"].size // len(x)))
        for first in range(0, len(x), chunk):
            sl = slice(first, first + chunk)
            checked = errors({k: v[sl] for k, v in output.items()}, margin[sl])
            for key, stats in checked.items():
                max_errors[key] = max(max_errors.get(key, 0.0), stats["max_abs"])
        del output

    return {
        "input_sha256": _hash_arrays(x),
        "dmatrix_s": dmatrix_s,
        "order": order,
        "samples_s": samples,
        "median_s": {key: median(values) for key, values in samples.items()},
        "paired_speedup": {
            f"{b}_vs_{a}": median(ta / tb for ta, tb in zip(samples[a], samples[b], strict=True))
            for a, b in PAIRS
        },
        "errors": {key: {"max_abs": value} for key, value in max_errors.items()},
    }


def benchmark(name, size, data, args):
    x, y, test, objective, digest = data
    rounds, depth = MODEL_GRID[size]
    params = dict(
        max_depth=depth, objective=objective, eta=0.01, tree_method="hist",
        nthread=args.nthread, device="cpu", seed=args.seed,
    )
    if objective == "multi:softmax":
        params["num_class"] = int(y.max()) + 1
    start = time.perf_counter()
    booster = xgb.train(params, xgb.QuantileDMatrix(x, y, nthread=args.nthread), rounds)
    setup = {"train_s": time.perf_counter() - start}
    info = model_info(booster)
    models = {}
    for key in ENGINES[1:]:
        start = time.perf_counter()
        models[key] = MetalTreeExplainer.from_xgboost(booster, algorithm=key, accumulation="atomic")
        setup[f"compile_{key}_s"] = time.perf_counter() - start
    points = models["quadrature"].quadrature_points
    if points != max(info["paths_by_order"]) or models["treeshap"].quadrature_points:
        raise ValueError("Unexpected quadrature order")
    print(f"{name} {size}  {info['trees']} trees  {info['leaves']} leaves", flush=True)
    rng = random.Random(args.seed)
    batches = {}
    for rows in args.batches:
        repeats = args.rounds * (4 if rows <= 128 else 2 if rows <= 1024 else 1)
        cell = measure_batch(booster, models, test[:rows], args.nthread, args.warmup, repeats, rng)
        cell["tree_kernel"] = models["quadrature"].last_timings.get("tree_kernel")
        batches[rows] = cell
        times = "  ".join(f"{key} {cell['median_s'][key] * 1000:.4f}" for key in ENGINES)
        print(f"  {rows:5d} rows  {times} ms", flush=True)
    return {
        **info,
        "dataset": name, "source": SOURCES[name], "dataset_sha256": digest,
        "size": size, "train_rows": len(x), "features": x.shape[1],
        "depth": depth, "boosting_rounds": rounds, "params": params,
        "quadrature_points": points, "setup": setup, "batches": batches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xgboost-source", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--sizes", nargs="+", choices=["small", "med"], default=["small", "med"])
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    parser.add_argument("--rounds", type=int, default=6, help="Base rounds, a multiple of six")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--nthread", type=int, default=16)
    args = parser.parse_args()
    if min(args.rounds, args.warmup, args.nthread) < 1 or args.rounds % 6 or args.seed < 0:
        parser.error("Use positive settings, rounds divisible by six and a nonnegative seed")
    if any(len(seq) != len(set(seq)) for seq in (args.datasets, args.sizes, args.batches)):
        parser.error("Duplicate datasets, sizes or batch sizes")
    if min(args.batches) < 1 or max(args.batches) > HOLDOUT:
        parser.error(f"Use batch sizes from 1 to {HOLDOUT}")
    args.batches.sort()
    env = environment(args.xgboost_source)
    env["scikit_learn"] = sklearn.__version__
    env["pandas"] = pd.__version__
    env["scripts_sha256"] = {
        name: _sha256_path(Path(__file__).with_name(name))
        for name in (Path(__file__).name, "benchmark_mac.py", "benchmark_quadrature.py")
    }
    del env["benchmark_sha256"]  # environment() hashes the shared helper, not this script
    report = {
        "schema": "metal_treeshap.real_batches.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": env,
        "design": {
            "datasets": args.datasets, "sizes": args.sizes, "batches": args.batches,
            "holdout_rows": HOLDOUT, "seed": args.seed, "nthread": args.nthread,
            "warmup": args.warmup, "base_rounds": args.rounds, "accumulation": "atomic",
            "rounds": "4x base through 128 rows, 2x through 1024, 1x thereafter",
            "speedup": "median of paired wall-time ratios",
            "absolute_tolerance": TOLERANCE,
        },
        "workloads": {},
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for name in args.datasets:
        data = split(name, args.seed)
        for size in args.sizes:
            report["workloads"][f"{name}-{size}"] = benchmark(name, size, data, args)
            tmp = args.output.with_suffix(".partial")
            tmp.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
