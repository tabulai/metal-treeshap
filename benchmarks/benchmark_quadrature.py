#!/usr/bin/env python3
"""Compare XGBoost CPU and both installed Metal SHAP algorithms on identical inputs.

    python benchmarks/benchmark_quadrature.py --output /tmp/quadrature.json

Select packages with the Python environment. --xgboost-source records the checkout
separately from the loaded library, which may be built from a different revision.
"""

from __future__ import annotations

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
from typing import NamedTuple

import numpy as np
import xgboost as xgb

import metal_treeshap as mts


class Workload(NamedTuple):
    train_rows: int
    features: int
    boosting_rounds: int
    depth: int
    eta: float
    groups: int = 1


WORKLOADS = {
    "shallow": Workload(4000, 12, 200, 4, 0.05),
    "stress": Workload(4000, 12, 500, 8, 0.03),
    "wide": Workload(6000, 256, 400, 6, 0.04),
    "multiclass": Workload(6000, 32, 150, 6, 0.05, 8),
    "deep": Workload(6000, 32, 50, 12, 0.04),
    "depth24": Workload(4000, 64, 16, 24, 0.05),
}
TOLERANCE = 1e-3
PAIRS = (("cpu", "treeshap"), ("cpu", "quadrature"), ("treeshap", "quadrature"))


def environment(source: Path | None) -> dict:
    build = dict(xgb.build_info())
    library = Path(build.pop("libxgboost")).resolve()
    package = Path(mts.__file__).resolve().parent
    print(f"XGBoost {xgb.__version__} from {library}\nMetal package from {package}")
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "xgboost": xgb.__version__,
        "libxgboost": library.name,
        "xgboost_build_info": build,
        "libxgboost_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "metal_treeshap": mts.__version__,
        "metal_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(package.iterdir())
            if p.suffix in (".metal", ".so", ".py")
        },
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, capture_output=True
        )
        info["chip"] = chip.stdout.strip() or "unavailable"
    if source is not None:
        commit = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        info["xgboost_checkout"] = {"commit": commit}
        if build.get("GIT_HASH") and not commit.startswith(build["GIT_HASH"]):
            raise ValueError("Loaded XGBoost build hash differs from --xgboost-source")
    return info


def train(name: str, spec: Workload, args: argparse.Namespace):
    # Mirror phase2_workloads.py's synthetic inputs in memory, without writing
    # the CSV files or running an extra attribution pass to freeze a fixture.
    rng = np.random.default_rng(args.seed)

    def matrix(rows: int) -> np.ndarray:
        x = rng.normal(size=(rows, spec.features)).astype(np.float32)
        x[rng.random(x.shape) < 0.03] = np.nan
        return x

    x = matrix(spec.train_rows)
    safe = np.nan_to_num(x)
    params = dict(
        objective="reg:squarederror",
        max_depth=spec.depth,
        eta=spec.eta,
        tree_method="hist",
        seed=args.seed,
        nthread=args.nthread,
        device="cpu",
    )
    if spec.groups > 1:
        projection = rng.normal(0, 0.65, (spec.features, spec.groups)).astype(np.float32)
        with np.errstate(all="ignore"):  # Accelerate may set spurious FP flags
            logits = safe @ projection
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite training logits")
        logits += 0.55 * np.sin(safe[:, : spec.groups])
        logits += rng.normal(0, 0.25, logits.shape)
        y = logits.argmax(axis=1)
        y[: spec.groups] = np.arange(spec.groups)
        params.update(objective="multi:softprob", num_class=spec.groups)
    elif name == "depth24":
        # A deliberately overfit model for exercising 16-point integration.
        # Noise targets produce long, irregular paths with few repeated features.
        y = rng.normal(size=spec.train_rows)
    elif name in ("wide", "deep"):
        weights = np.linspace(1.4, 0.2, 16, dtype=np.float32)
        with np.errstate(all="ignore"):
            y = (
                np.tanh(safe[:, :16]) @ weights
                + 0.7 * safe[:, 0] * safe[:, 8]
                - 0.5 * safe[:, 3] * safe[:, 12]
                + rng.normal(0, 0.2, spec.train_rows)
            )
    else:
        y = (
            1.7 * safe[:, 0]
            - 1.1 * safe[:, 1] ** 2
            + 0.8 * safe[:, 2] * safe[:, 3]
            + np.sin(safe[:, 4])
            + rng.normal(0, 0.15, spec.train_rows)
        )
    if not np.isfinite(y).all():
        raise ValueError("Non-finite training targets")
    dtrain = xgb.DMatrix(x, label=y.astype(np.float32), nthread=args.nthread)
    booster = xgb.train(params, dtrain, num_boost_round=spec.boosting_rounds)
    if name in ("wide", "deep", "multiclass"):
        rng = np.random.default_rng(args.seed + 1)
    return booster, np.ascontiguousarray(matrix(args.rows))


def model_info(booster: xgb.Booster) -> dict:
    raw = booster.save_raw(raw_format="json")
    trees = json.loads(raw)["learner"]["gradient_booster"]["model"]["trees"]
    leaves = max_distinct = 0
    order_counts = {}
    for tree in trees:
        stack = [(0, 0)]
        while stack:
            node, seen = stack.pop()
            left = tree["left_children"][node]
            if left == -1:
                leaves += 1
                d = seen.bit_count()
                max_distinct = max(max_distinct, d)
                points = next(n for n in (0, 1, 2, 4, 8, 16) if 2 * n >= d)
                order_counts[points] = order_counts.get(points, 0) + 1
            else:
                seen |= 1 << tree["split_indices"][node]
                stack.extend(((left, seen), (tree["right_children"][node], seen)))
    return {
        "trees": len(trees),
        "leaves": leaves,
        "max_distinct_features": max_distinct,
        "paths_by_order": dict(sorted(order_counts.items())),
        "model_sha256": hashlib.sha256(raw).hexdigest(),
    }


def errors(outputs: dict, margin: np.ndarray) -> dict:
    # Check every timed result, including the bias column, outside the timer.
    def measure(delta):
        absolute = np.abs(delta)
        return {"max_abs": float(absolute.max()), "mean_abs": float(absolute.mean())}

    result = {}
    for engine, values in outputs.items():
        if values.shape[:-1] != margin.shape or values.shape != outputs["cpu"].shape:
            raise ValueError(f"{engine} output shape {values.shape} disagrees with CPU")
        result[f"{engine}_sum_vs_margin"] = measure(values.sum(-1, dtype=np.float64) - margin)
    for left, right in PAIRS:
        result[f"{left}_vs_{right}"] = measure(
            np.subtract(outputs[left], outputs[right], dtype=np.float64)
        )
    for key, stats in result.items():
        if not stats["max_abs"] <= TOLERANCE:  # also rejects NaN and inf
            raise ValueError(f"{key} error {stats['max_abs']} exceeds {TOLERANCE}")
    return result


def benchmark(name: str, args: argparse.Namespace) -> dict:
    spec = WORKLOADS[name]
    start = time.perf_counter()
    booster, x = train(name, spec, args)
    setup = {"generate_and_train": time.perf_counter() - start}
    start = time.perf_counter()
    dtest = xgb.DMatrix(x, nthread=args.nthread)
    setup["cpu_dmatrix"] = time.perf_counter() - start
    margin = booster.predict(dtest, output_margin=True)
    runners = {"cpu": partial(booster.predict, dtest, pred_contribs=True)}
    points = {}
    models = {}
    for algorithm in ("treeshap", "quadrature"):
        start = time.perf_counter()
        model = mts.MetalTreeExplainer.from_xgboost(
            booster, algorithm=algorithm, accumulation="atomic"
        )
        setup[f"compile_{algorithm}"] = time.perf_counter() - start
        models[algorithm] = model
        points[algorithm] = model.quadrature_points
        runners[algorithm] = partial(model.shap_values, x)
    metadata = model_info(booster)
    if name == "deep" and metadata["max_distinct_features"] <= 8:
        raise ValueError("Deep workload needs a path with more than eight distinct features")
    if points["treeshap"] != 0 or points["quadrature"] != max(metadata["paths_by_order"]):
        raise ValueError(f"Unexpected quadrature orders {points}")

    for i in range(args.warmup):
        for engine, run in runners.items():
            start = time.perf_counter()
            run()
            if i == 0:
                setup[f"first_call_{engine}"] = time.perf_counter() - start

    rng = random.Random(args.seed)
    samples = {engine: [] for engine in runners}
    orders, checks = [], []
    # Rotate a seeded permutation so each engine takes every timing position
    # once per three rounds, even in the short default run.
    order = list(runners)
    for i in range(args.rounds):
        if i % len(runners) == 0:
            order = rng.sample(list(runners), len(runners))
        else:
            order = order[1:] + order[:1]
        orders.append(order)
        outputs = {}
        for engine in order:
            start = time.perf_counter()
            outputs[engine] = runners[engine]()
            samples[engine].append(time.perf_counter() - start)
        checks.append(errors(outputs, margin))
    return {
        **spec._asdict(),
        **metadata,
        "input_sha256": hashlib.sha256(x).hexdigest(),
        "quadrature_points": points,
        "tree_kernel": models["quadrature"].last_timings.get("tree_kernel"),
        "setup_s": setup,
        "order": orders,
        "samples_s": samples,
        "median_s": {key: median(values) for key, values in samples.items()},
        "paired_speedup": {
            f"{b}_vs_{a}": median(ta / tb for ta, tb in zip(samples[a], samples[b], strict=True))
            for a, b in PAIRS
        },
        "errors": {
            key: {
                "max_abs": max(c[key]["max_abs"] for c in checks),
                "mean_abs": sum(c[key]["mean_abs"] for c in checks) / args.rounds,
            }
            for key in checks[0]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xgboost-source", type=Path, help="Record checkout revision only")
    parser.add_argument("--workloads", default=",".join(WORKLOADS), help="Comma-separated names")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--nthread", type=int, default=16)
    args = parser.parse_args()
    names = args.workloads.split(",")
    if len(set(names)) != len(names) or set(names) - WORKLOADS.keys():
        parser.error(f"Select distinct workloads from {', '.join(WORKLOADS)}")
    if min(args.rows, args.rounds, args.nthread) <= 0 or min(args.warmup, args.seed) < 0:
        parser.error(
            "Rows, rounds and nthread must be positive. Warmup and seed must be nonnegative."
        )
    report = {
        "schema": "metal_treeshap.quadrature.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": environment(args.xgboost_source),
        "design": {
            "rows": args.rows,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "seed": args.seed,
            "nthread": args.nthread,
            "accumulation": "atomic",
            "absolute_tolerance": TOLERANCE,
            "speedup": "median of paired wall-time ratios",
        },
        "workloads": {},
    }
    for name in names:
        result = benchmark(name, args)
        report["workloads"][name] = result
        print(name, result["median_s"], result["paired_speedup"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
