"""Compare stock XGBoost CPU with the default Metal kernel on the A/B model grid.

Supply the A/B cache to reuse saved models and holdouts. An empty directory
trains them with the installed XGBoost version before measuring SHAP.
"""

import argparse
import csv
import hashlib
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import xgboost as xgb

from benchmark_mac import MODEL_GRID, _hash_arrays, _sha256_path
from benchmark_quadrature import WORKLOADS, environment
from benchmark_quadrature_ab import NTHREAD, measure_pair, prepare
from benchmark_real_batches import SOURCES
from metal_treeshap import MetalTreeExplainer

ROUNDS = {1: 24, 32: 24, 256: 12, 1024: 12, 8192: 6}
WARMUP = 2


def measure(booster, explainer, x, rounds):
    start = time.perf_counter()
    matrix = xgb.DMatrix(x, nthread=NTHREAD)
    dmatrix_s = time.perf_counter() - start
    margin = booster.predict(matrix, output_margin=True, strict_shape=True)
    calls = {
        "baseline": partial(booster.predict, matrix, pred_contribs=True),
        "candidate": partial(explainer.shap_values, x),
    }
    result = measure_pair(calls, x.shape[1], margin, WARMUP, rounds)
    samples, medians = result["samples_s"], result["median_s"]
    return {
        "dmatrix_s": dmatrix_s,
        "tree_kernel": explainer.last_timings.get("tree_kernel"),
        "rounds": rounds,
        "samples_s": {"cpu": samples["baseline"], "metal": samples["candidate"]},
        "cpu_ms": medians["baseline"] * 1000,
        "metal_ms": medians["candidate"] * 1000,
        "paired_speedup": result["paired_speedup"],
        "metal_wins": result["candidate_wins"],
        "max_abs_error": result["max_abs_error"],
    }


def benchmark(name, cache):
    booster, test = prepare(name, cache)
    test = np.ascontiguousarray(test, dtype=np.float32)
    if len(test) < max(ROUNDS) or test.shape[1] != booster.num_features():
        raise ValueError(f"Unexpected test matrix for {name}: {test.shape}")
    model = cache / f"{name}.json"
    start = time.perf_counter()
    explainer = MetalTreeExplainer.from_xgboost(str(model))
    compile_s = time.perf_counter() - start
    batches = {}
    for rows, rounds in ROUNDS.items():
        x = test[:rows]
        batch = measure(booster, explainer, x, rounds)
        # Match the original synthetic and real-data benchmark hash conventions.
        batch["input_sha256"] = (
            hashlib.sha256(x).hexdigest() if name in WORKLOADS else _hash_arrays(x)
        )
        batches[rows] = batch
        print(
            f"{name} {rows} rows  CPU {batch['cpu_ms']:.4f} ms  "
            f"Metal {batch['metal_ms']:.4f} ms  {batch['paired_speedup']:.2f}x",
            flush=True,
        )
    return {
        "metal_compile_s": compile_s,
        "trees": len(booster.get_dump()),
        "features": test.shape[1],
        "model_sha256": _sha256_path(model),
        "batches": batches,
    }


def write_csv(report, path):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "xgboost_cpu_version",
                "workload",
                "model",
                "trees",
                "features",
                "rows",
                "cpu_median_ms",
                "metal_median_ms",
                "median_paired_speedup",
                "rounds",
                "metal_wins",
                "max_abs_shap_diff",
                "max_abs_metal_sum_vs_margin",
                "metal_compile_ms",
                "dmatrix_ms",
                "tree_kernel",
            ]
        )
        for name, work in report["workloads"].items():
            label = "Synthetic"
            if name not in WORKLOADS:
                rounds, depth = MODEL_GRID[name.split("-")[-1]]
                label = f"{rounds} rounds, depth {depth}"
            for rows, b in work["batches"].items():
                err = b["max_abs_error"]
                writer.writerow(
                    [
                        report["environment"]["xgboost"],
                        name,
                        label,
                        work["trees"],
                        work["features"],
                        rows,
                        round(b["cpu_ms"], 6),
                        round(b["metal_ms"], 6),
                        round(b["paired_speedup"], 6),
                        b["rounds"],
                        b["metal_wins"],
                        err["baseline_vs_candidate"],
                        err["candidate_sum_vs_margin"],
                        work["metal_compile_s"] * 1000,
                        b["dmatrix_s"] * 1000,
                        b.get("tree_kernel"),
                    ]
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.csv and args.csv.resolve() == args.output.resolve():
        parser.error("Use distinct CSV and JSON paths")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = environment(None)
    env["benchmark_sha256"] = _sha256_path(Path(__file__))
    env["paired_helper_sha256"] = _sha256_path(
        Path(__file__).with_name("benchmark_quadrature_ab.py")
    )
    report = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": env,
        "nthread": NTHREAD,
        "design": (
            "CPU predict(pred_contribs=True) on a prepared DMatrix and default Metal shap_values "
            "on contiguous FP32. Two warmups, then alternating order starting with CPU. Median "
            "paired CPU / Metal wall time. Excludes training, compilation and DMatrix creation. "
            "Error keys baseline=CPU, candidate=Metal."
        ),
        "workloads": {},
    }
    names = [f"{dataset}-{size}" for size in ("med", "small") for dataset in SOURCES]
    for name in [*names, *WORKLOADS]:
        report["workloads"][name] = benchmark(name, args.cache_dir)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        write_csv(report, args.csv)


if __name__ == "__main__":
    main()
