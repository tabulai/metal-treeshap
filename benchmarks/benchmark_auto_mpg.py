#!/usr/bin/env python3
"""Reproduce the Auto MPG comparison with the TabularBenchmarks datasets/auto/input CSVs.

First use Python with XGBoost 3.1.2 to train the notebook's model.
    python benchmarks/benchmark_auto_mpg.py --data INPUT --model auto.json --train

Then use XGBoost 3.4.1, put the unpacked v0.1.0 wheel first on PYTHONPATH
and build the candidate with CXXFLAGS="-DNB_DOMAIN=metal_ab_candidate".
    python benchmarks/benchmark_auto_mpg.py --data INPUT --model auto.json \
        --candidate UNPACKED_WHEEL --output results.json
"""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import time
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import xgboost as xgb

PARAMS = dict(
    objective="reg:squarederror",
    max_depth=6,
    eta=0.05,
    tree_method="hist",
    subsample=0.9,
    seed=42,
    nthread=16,
)
TREES = 400


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_models(model, candidate):
    import metal_treeshap as original
    from benchmark_quadrature_ab import load_wheel

    package = Path(original.__file__).resolve().parent
    native = Path(original.explainer._require_native().__file__).resolve()
    if original.__version__ != "0.1.0" or native.parent != package:
        raise ValueError("Put the unpacked v0.1.0 wheel first on PYTHONPATH")
    shader = package / "treeshap.metal"
    baseline = partial(original.MetalTreeExplainer.from_xgboost, kernel=shader)
    optimized, wheel = load_wheel(candidate, "metal_treeshap_ab")
    hashes = wheel["sha256"]
    source = Path(__file__).resolve().parents[1] / "shaders/treeshap.metal"
    if hashes["treeshap.metal"] != sha256(source):
        raise ValueError("Candidate shader differs from this checkout")
    (native_hash,) = [v for k, v in hashes.items() if k.startswith("_native.")]
    versions = {
        "v0.1.0": {"shader_sha256": sha256(shader), "native_sha256": sha256(native)},
        "optimized": {
            "shader_sha256": hashes["treeshap.metal"],
            "native_sha256": native_hash,
        },
    }
    explainers = {}
    for key, compile_model in (("v0.1.0", baseline), ("optimized", optimized)):
        start = time.perf_counter()
        explainers[key] = compile_model(str(model))
        versions[key].update(
            setup_s=time.perf_counter() - start, bins=explainers[key].num_bins
        )
    if explainers["optimized"].quadrature_points != 4:
        raise ValueError("Expected four-point quadrature on the Auto MPG model")
    return explainers, versions


def validate(outputs, reference, margin, errors):
    for key, values in outputs.items():
        if values.shape != reference.shape:
            raise ValueError(f"Unexpected shape for {key}: {values.shape}")
        difference = float(np.abs(values - reference).max())
        gap = float(np.abs(values.sum(axis=-1, dtype=np.float64) - margin).max())
        if not (difference < 1e-3 and gap < 1e-3):
            raise ValueError(
                f"{key} attribution error {difference}, margin error {gap}"
            )
        errors[key] = max(errors.get(key, 0), difference)
        name = f"{key}_sum_vs_margin"
        errors[name] = max(errors.get(name, 0), gap)


def measure(booster, explainers, x, rng):
    matrix = xgb.DMatrix(x, nthread=PARAMS["nthread"])
    margin = booster.predict(matrix, output_margin=True)
    cpu = partial(booster.predict, matrix, pred_contribs=True)
    gpu = {k: partial(e.shap_values, x) for k, e in explainers.items()}
    errors = {}
    reference = cpu()
    validate({k: fn() for k, fn in gpu.items()}, reference, margin, errors)
    runners = {"cpu": cpu, **gpu}
    samples = {k: [] for k in runners}
    orders = []
    for i in range(3):
        # Preserve the original seeded order, alternating the two Metal calls.
        pair = list(gpu) if i % 2 == 0 else list(reversed(gpu))
        cpu_first = rng.sample(["cpu", "gpu"], k=2)[0] == "cpu"
        order = ["cpu", *pair] if cpu_first else [*pair, "cpu"]
        orders.append(order)
        outputs = {}
        for key in order:
            fn = runners[key]
            start = time.perf_counter()
            outputs[key] = fn()
            samples[key].append(time.perf_counter() - start)
        validate(outputs, reference, margin, errors)
    ms = {k: 1000 * median(v) for k, v in samples.items()}
    return {
        "median_ms": ms,
        "speedups": {
            "v010_cpu": ms["cpu"] / ms["v0.1.0"],
            "optimized_cpu": ms["cpu"] / ms["optimized"],
            "optimized_v010": ms["v0.1.0"] / ms["optimized"],
        },
        "samples_s": samples,
        "order": orders,
        "errors": errors,
        "x_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--train", action="store_true", help="Save the model and exit")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    version = "3.1.2" if args.train else "3.4.1"
    if xgb.__version__ != version:
        parser.error(f"This step requires XGBoost {version}, found {xgb.__version__}")
    if args.model.suffix != ".json":
        parser.error("Use a .json model path")
    if args.train and (args.candidate or args.output):
        parser.error("--train only needs --data and --model")
    if not args.train and (not args.candidate or not args.output):
        parser.error("Benchmarking requires --candidate and --output")
    if args.output and args.output.resolve() == args.model.resolve():
        parser.error("Use distinct model and output paths")
    return args


def main():
    args = parse_args()
    train = pd.read_csv(args.data / "train_auto.csv")
    test = pd.read_csv(args.data / "test_auto.csv")
    features = train.drop(columns="ground_truth")
    x_train = features.to_numpy(dtype=np.float32)
    x_test = test[features.columns].to_numpy(dtype=np.float32)
    if x_train.shape != (314, 7) or x_test.shape != (78, 7):
        raise ValueError("Expected the original Auto MPG train and test splits")
    if args.train:
        matrix = xgb.DMatrix(
            x_train, label=train["ground_truth"].to_numpy(dtype=np.float32)
        )
        args.model.parent.mkdir(parents=True, exist_ok=True)
        xgb.train(PARAMS, matrix, num_boost_round=TREES).save_model(args.model)
        return

    booster = xgb.Booster(
        model_file=args.model, params={"device": "cpu", "nthread": PARAMS["nthread"]}
    )
    if (
        json.loads(args.model.read_text())["version"] != [3, 1, 2]
        or booster.num_boosted_rounds() != TREES
    ):
        raise ValueError("Expected a 400-tree model saved by XGBoost 3.1.2")
    explainers, versions = compile_models(args.model, args.candidate)
    build = xgb.build_info()
    build["library_sha256"] = sha256(Path(build.pop("libxgboost")))
    report = {
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "threads": PARAMS["nthread"],
        "macOS": platform.mac_ver()[0],
        "xgboost": xgb.__version__,
        "training_xgboost": "3.1.2",
        "build": build,
        "params": PARAMS,
        "trees": TREES,
        "model_sha256": sha256(args.model),
        "versions": versions,
        "input_sha256": {
            p: sha256(args.data / p) for p in ("train_auto.csv", "test_auto.csv")
        },
        "design": "One warmup and three interleaved samples per engine. Ratios of median wall times, "
        "as in the original notebook. CPU and both GPU versions use the same model. Setup and DMatrix "
        "creation excluded. Larger batches repeat the 314 training and 78 test rows in order, "
        "truncated to the requested size.",
        "workloads": {},
        "test_errors": {},
    }
    dm = xgb.DMatrix(x_test, nthread=PARAMS["nthread"])
    validate(
        {k: e.shap_values(x_test) for k, e in explainers.items()},
        booster.predict(dm, pred_contribs=True),
        booster.predict(dm, output_margin=True),
        report["test_errors"],
    )
    rng = random.Random(0)
    base = np.vstack([x_train, x_test])
    for n in (392, 8000, 64000):
        x = base if n == len(base) else np.tile(base, (n // len(base) + 1, 1))[:n]
        result = measure(booster, explainers, x, rng)
        result["tree_kernel"] = explainers["optimized"].last_timings.get("tree_kernel")
        report["workloads"][n] = result
        print(n, result["median_ms"], result["speedups"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
