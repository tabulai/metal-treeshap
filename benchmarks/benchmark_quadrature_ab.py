#!/usr/bin/env python3
"""Compare two unpacked Metal wheels on the same models and nested input batches.

Build the candidate wheel with CXXFLAGS="-DNB_DOMAIN=metal_ab_candidate" so
nanobind gives its native types an independent registry. Example invocation

    python benchmarks/benchmark_quadrature_ab.py \
        --baseline build-quadrature/default-wheel --candidate build-fast/optimized-wheel \
        --cache-dir build-fast/cache --rows 1024,8192 --output build-fast/ab.json

The optional cache contains one NAME.json booster and one NAME.npy test matrix
per workload. Use a fresh directory when changing XGBoost or the input data.
For more samples on small batches, use --rounds-by-rows 1:120,32:120,256:40,1024:20,8192:10.
Use --baseline-tree-kernel and --candidate-tree-kernel to request specific kernels.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
import time
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

SEED = 20260712
NTHREAD = 16
SYNTHETIC_ROWS = 8192
ENGINES = ("baseline", "candidate")


def parse_rounds_by_rows(value: str) -> dict[int, int]:
    result = {}
    for item in value.split(","):
        try:
            rows, rounds = map(int, item.split(":"))
        except ValueError as exc:
            raise argparse.ArgumentTypeError("Expected ROWS:ROUNDS pairs") from exc
        if rows < 1 or rows in result:
            raise argparse.ArgumentTypeError("Use distinct positive row counts")
        if rounds < 2 or rounds % 2:
            raise argparse.ArgumentTypeError("Round counts must be positive and even")
        result[rows] = rounds
    return result


def load_wheel(root: Path, name: str, tree_kernel: str = "auto"):
    package = root.resolve() / "metal_treeshap"
    spec = importlib.util.spec_from_file_location(name, package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    native = module.explainer._require_native()
    if not hasattr(native, "NativeExplainer"):
        raise RuntimeError("Rebuild the candidate with CXXFLAGS=-DNB_DOMAIN=metal_ab_candidate")
    if Path(native.__file__).resolve().parent != package:
        raise RuntimeError(f"Wrong native extension loaded for {name}")
    # The public from_xgboost forwards keyword arguments to from_paths. Older
    # wheels have a single kernel choice and must not receive the new keyword.
    options = {}
    parameters = inspect.signature(module.MetalTreeExplainer.from_paths).parameters
    if "tree_kernel" in parameters:
        options["tree_kernel"] = tree_kernel
    elif tree_kernel != "auto":
        raise ValueError(f"{root} does not support tree_kernel={tree_kernel!r}")
    # The default resource lookup uses the canonical package name in both
    # wheels. Pin each shader explicitly to avoid timing the same code twice.
    compile_model = partial(
        module.MetalTreeExplainer.from_xgboost,
        kernel=package / "treeshap.metal",
        algorithm="quadrature",
        accumulation="atomic",
        **options,
    )
    return compile_model, {
        "version": module.__version__,
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(package.iterdir())
            if p.suffix in (".metal", ".so", ".py")
        },
    }


def prepare(name: str, cache: Path | None):
    from benchmark_quadrature import WORKLOADS, train
    from benchmark_real_batches import MODEL_GRID, split

    if cache is not None:
        model_file, inputs = cache / f"{name}.json", cache / f"{name}.npy"
        if model_file.is_file() and inputs.is_file():
            booster = xgb.Booster(
                model_file=model_file, params={"device": "cpu", "nthread": NTHREAD}
            )
            return booster, np.load(inputs, allow_pickle=False)

    if name in WORKLOADS:
        # Generating fewer rows changes the RNG stream used for the missing mask.
        args = argparse.Namespace(rows=SYNTHETIC_ROWS, seed=SEED, nthread=NTHREAD)
        booster, test = train(name, WORKLOADS[name], args)
    else:
        dataset, size = name.split("-")
        x, y, test, objective, _ = split(dataset, SEED)
        rounds, depth = MODEL_GRID[size]
        params = dict(
            max_depth=depth,
            objective=objective,
            eta=0.01,
            tree_method="hist",
            nthread=NTHREAD,
            device="cpu",
            seed=SEED,
        )
        if objective == "multi:softmax":
            params["num_class"] = int(y.max()) + 1
        booster = xgb.train(params, xgb.QuantileDMatrix(x, y, nthread=NTHREAD), rounds)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        booster.save_model(model_file)
        np.save(inputs, test, allow_pickle=False)
    return booster, test


def check(outputs, margin, features, errors, tolerance):
    rows, groups = margin.shape
    shape = (rows, features + 1) if groups == 1 else (rows, groups, features + 1)
    for key, values in outputs.items():
        if values.shape != shape:
            raise ValueError(f"{key} returned {values.shape}, expected {shape}")

    def record(key, delta):
        error = float(np.max(np.abs(delta)))
        if not error <= tolerance:  # Reject non-finite results too.
            raise ValueError(f"{key} maximum absolute error {error} exceeds {tolerance}")
        errors[key] = max(errors.get(key, 0.0), error)

    # Bound temporary float64 buffers on the 10-class, 784-feature workload.
    chunk = max(1, 2**20 // (groups * (features + 1)))
    for first in range(0, rows, chunk):
        sl = slice(first, first + chunk)
        for key, values in outputs.items():
            sums = values[sl].sum(axis=-1, dtype=np.float64).reshape(-1, groups)
            record(f"{key}_sum_vs_margin", sums - margin[sl])
        diff = np.subtract(outputs["baseline"][sl], outputs["candidate"][sl], dtype=np.float64)
        record("baseline_vs_candidate", diff)


def measure_pair(run, features, margin, warmup, rounds):
    """Alternate two SHAP calls, validating both outputs outside the timers."""
    from benchmark_quadrature import TOLERANCE

    for _ in range(warmup):
        for fn in run.values():
            fn()
    samples = {key: [] for key in ENGINES}
    errors = {}
    order = [ENGINES, ENGINES[::-1]] * (rounds // 2)
    for pair in order:
        outputs = {}
        for key in pair:
            fn = run[key]
            start = time.perf_counter_ns()
            outputs[key] = fn()
            samples[key].append((time.perf_counter_ns() - start) * 1e-9)
        check(outputs, margin, features, errors, TOLERANCE)
        del outputs
    ratios = [a / b for a, b in zip(samples["baseline"], samples["candidate"], strict=True)]
    return {
        "order": order,
        "samples_s": samples,
        "median_s": {key: median(values) for key, values in samples.items()},
        "paired_speedup": median(ratios),
        "candidate_wins": sum(r > 1 for r in ratios),
        "max_abs_error": errors,
    }


def benchmark(name, compilers, args):
    from benchmark_mac import _hash_arrays
    from benchmark_quadrature import WORKLOADS, model_info
    from benchmark_real_batches import HOLDOUT

    booster, test = prepare(name, args.cache_dir)
    test = np.ascontiguousarray(test, dtype=np.float32)
    synthetic = name in WORKLOADS
    expected = (SYNTHETIC_ROWS if synthetic else HOLDOUT, booster.num_features())
    if test.shape != expected:
        raise ValueError(f"{name} matrix shape {test.shape} differs from {expected}")
    info = model_info(booster)
    models, compile_s = {}, {}
    for key, compile_model in compilers.items():
        start = time.perf_counter()
        models[key] = compile_model(booster)
        compile_s[key] = time.perf_counter() - start
        if models[key].quadrature_points != max(info["paths_by_order"]):
            raise ValueError(f"Unexpected {key} quadrature order on {name}")
    margin = booster.predict(
        xgb.DMatrix(test, nthread=NTHREAD), output_margin=True, strict_shape=True
    )
    batches = {}
    for rows in args.rows:
        x = test[:rows]
        run = {key: partial(model.shap_values, x) for key, model in models.items()}
        result = measure_pair(
            run, x.shape[1], margin[:rows], args.warmup, args.rounds_by_rows[rows]
        )
        for key, model in models.items():
            timings = getattr(model, "last_timings", None)
            if timings and "tree_kernel" in timings:
                result.setdefault("tree_kernel", {})[key] = timings["tree_kernel"]
        # Match the differing hash conventions of the two original benchmarks.
        result["input_sha256"] = hashlib.sha256(x).hexdigest() if synthetic else _hash_arrays(x)
        batches[rows] = result
        times = "  ".join(f"{k} {v * 1000:.4f} ms" for k, v in result["median_s"].items())
        print(f"{name} {rows}  {times}  {result['paired_speedup']:.3f}x", flush=True)
    return {**info, "features": test.shape[1], "compile_s": compile_s, "batches": batches}


def parse_args(parser):
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    for key in ENGINES:
        parser.add_argument(
            f"--{key}-tree-kernel", choices=("auto", "fused", "compact"), default="auto"
        )
    parser.add_argument("--workloads", help="Comma-separated synthetic or dataset-size names")
    parser.add_argument(
        "--rows",
        type=lambda s: [int(n) for n in s.split(",")],
        help="Comma-separated batch sizes. Defaults to the override keys or 1024,8192.",
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument(
        "--rounds-by-rows",
        type=parse_rounds_by_rows,
        default={},
        metavar="ROWS:ROUNDS,...",
        help="Override --rounds at specified sizes, e.g. 1:120,8192:10. Counts must be even.",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--xgboost-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rows is None:
        args.rows = list(args.rounds_by_rows) or [1024, 8192]
    if args.rounds_by_rows.keys() - set(args.rows):
        parser.error("--rounds-by-rows contains a batch size missing from --rows")
    if args.rounds < 2 or args.rounds % 2 or args.warmup < 0:
        parser.error("Use positive even rounds for balanced pairs and nonnegative warmups")
    if args.baseline.resolve() == args.candidate.resolve():
        parser.error("Supply two distinct unpacked wheel directories")
    args.rounds_by_rows = {n: args.rounds_by_rows.get(n, args.rounds) for n in args.rows}
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parse_args(parser)
    # Load the baseline under the public name before importing the shared
    # helpers, which themselves import metal_treeshap.
    compilers, wheels = {}, {}
    preferences = {k: getattr(args, f"{k}_tree_kernel") for k in ENGINES}
    for key, module in zip(ENGINES, ("metal_treeshap", "metal_treeshap_ab"), strict=True):
        compilers[key], wheels[key] = load_wheel(getattr(args, key), module, preferences[key])
    from benchmark_mac import _sha256_path
    from benchmark_quadrature import TOLERANCE, WORKLOADS, environment
    from benchmark_real_batches import HOLDOUT, SOURCES

    names = (
        args.workloads.split(",")
        if args.workloads
        else [*WORKLOADS, *(f"{s}-med" for s in SOURCES)]
    )
    valid = set(WORKLOADS) | {f"{s}-{size}" for s in SOURCES for size in ("small", "med")}
    if len(set(names)) != len(names) or set(names) - valid:
        parser.error(f"Select distinct workloads from {', '.join(sorted(valid))}")
    limit = SYNTHETIC_ROWS if set(names).intersection(WORKLOADS) else HOLDOUT
    if len(set(args.rows)) != len(args.rows) or min(args.rows) < 1 or max(args.rows) > limit:
        parser.error(f"Select distinct row counts from 1 to {limit}")

    env = environment(args.xgboost_source)
    for field in ("metal_treeshap", "metal_sha256", "benchmark_sha256"):
        del env[field]
    env.update(wheels=wheels, scikit_learn=sklearn.__version__, pandas=pd.__version__)
    env["scripts_sha256"] = {
        f: _sha256_path(Path(__file__).with_name(f))
        for f in (
            Path(__file__).name,
            "benchmark_mac.py",
            "benchmark_quadrature.py",
            "benchmark_real_batches.py",
        )
    }
    report = {
        "schema": "metal_treeshap.quadrature_ab.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": env,
        "design": {
            "rows": args.rows,
            "rounds": args.rounds,
            "rounds_by_rows": args.rounds_by_rows,
            "tree_kernel_requested": preferences,
            "warmup": args.warmup,
            "seed": SEED,
            "nthread": NTHREAD,
            "algorithm": "quadrature",
            "accumulation": "atomic",
            "speedup": "median paired baseline / candidate wall time",
            "absolute_tolerance": TOLERANCE,
        },
        "workloads": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    for name in names:
        report["workloads"][name] = benchmark(name, compilers, args)
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
