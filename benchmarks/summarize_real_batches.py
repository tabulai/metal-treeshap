#!/usr/bin/env python3
"""Validate a real-data batch benchmark and optionally export one CSV row per case."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import groupby, permutations, product
from math import isclose, isfinite
from operator import itemgetter
from pathlib import Path
from statistics import median

ENGINES = ("cpu", "treeshap", "quadrature")
ORDERS = set(permutations(ENGINES))
PAIRS = (("cpu", "treeshap"), ("cpu", "quadrature"), ("treeshap", "quadrature"))
ERRORS = [f"{a}_vs_{b}" for a, b in PAIRS] + [f"{e}_sum_vs_margin" for e in ENGINES]


def _finite(x):
    return type(x) in (int, float) and isfinite(x)


def _metrics(batch, tolerance):
    order = batch["order"]
    if (
        not isinstance(order, list)
        or not order
        or any(
            set(map(tuple, order[i : i + 6])) != ORDERS for i in range(0, len(order), 6)
        )
    ):
        raise ValueError("expected all six timing permutations in each block")
    samples = batch["samples_s"]
    result = {"rounds": len(order)}
    for engine in ENGINES:
        values = samples[engine]
        if not isinstance(values, list) or len(values) != len(order):
            raise ValueError(f"inconsistent sample count for {engine}")
        if not all(_finite(t) and t > 0 for t in values):
            raise ValueError(f"invalid or missing {engine} samples")
        elapsed = median(values)
        reported = batch["median_s"][engine]
        if not _finite(reported) or not isclose(reported, elapsed):
            raise ValueError(f"inconsistent {engine} median")
        result[f"{engine}_ms"] = 1000 * elapsed
    for a, b in PAIRS:
        key = f"{b}_vs_{a}"
        ratio = median(x / y for x, y in zip(samples[a], samples[b], strict=True))
        reported = batch["paired_speedup"][key]
        if not _finite(reported) or ratio <= 0 or not isclose(reported, ratio):
            raise ValueError(f"inconsistent paired speedup {key}")
        result[key] = ratio
    for key in ERRORS:
        error = batch["errors"][key]["max_abs"]
        if not _finite(error) or not 0 <= error <= tolerance:
            raise ValueError(f"{key} max_abs {error} outside [0, {tolerance}]")
        result[f"{key}_max_abs"] = error
    return result


def validate(report):
    """Return flat rows in design order with increasing batch sizes per workload."""
    design = report["design"]
    tolerance = design["absolute_tolerance"]
    if not _finite(tolerance) or tolerance < 0:
        raise ValueError("invalid absolute_tolerance")
    for key in ("datasets", "sizes", "batches"):
        axis = design[key]
        if not isinstance(axis, list) or not axis or len(set(axis)) != len(axis):
            raise ValueError(f"expected a nonempty list of unique {key}")
    if not all(isinstance(d, str) and d for d in design["datasets"]):
        raise ValueError("invalid dataset name")
    if set(design["sizes"]) - {"small", "med"}:
        raise ValueError("invalid model size")
    if not all(type(n) is int and n > 0 for n in design["batches"]):
        raise ValueError("invalid batch size")
    workloads = report["workloads"]
    grid = list(product(design["datasets"], design["sizes"]))
    if set(workloads) != {f"{d}-{s}" for d, s in grid}:
        raise ValueError("workloads do not match the design grid")
    rows = []
    dataset_hashes, input_hashes = {}, {}
    for dataset, size in grid:
        name = f"{dataset}-{size}"
        workload = workloads[name]
        if (workload["dataset"], workload["size"]) != (dataset, size):
            raise ValueError(f"{name} has inconsistent metadata")
        digest = workload["dataset_sha256"]
        if dataset_hashes.setdefault(dataset, digest) != digest:
            raise ValueError(f"{name} has a different dataset across model sizes")
        if set(workload["batches"]) != set(map(str, design["batches"])):
            raise ValueError(f"{name} batches do not match the design grid")
        metadata = {
            k: workload[k] for k in ("dataset", "size", "trees", "features", "depth")
        }
        for n in sorted(design["batches"]):
            try:
                batch = workload["batches"][str(n)]
                digest = batch["input_sha256"]
                if input_hashes.setdefault((dataset, n), digest) != digest:
                    raise ValueError("different held-out inputs across model sizes")
                metrics = _metrics(batch, tolerance)
                if "tree_kernel" in batch:
                    metrics["tree_kernel"] = batch["tree_kernel"]
                if "base_rounds" in design:
                    multiplier = 4 if n <= 128 else 2 if n <= 1024 else 1
                    if metrics["rounds"] != multiplier * design["base_rounds"]:
                        raise ValueError("round count does not match the design")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{name} at {n} rows: {exc}") from exc
            rows.append({**metadata, "rows": n, **metrics})
    return rows


def summarize(rows):
    print(
        "First row count with median paired speedup over CPU above 1x at this and every "
        "larger tested batch. Parentheses show the speedup at the largest batch."
    )
    for (dataset, size), cases in groupby(rows, itemgetter("dataset", "size")):
        cases = list(cases)
        parts = [f"{dataset}-{size} (max {cases[-1]['rows']} rows)"]
        for engine in ENGINES[1:]:
            key = f"{engine}_vs_cpu"
            first = "none"
            for row in reversed(cases):
                if row[key] <= 1:
                    break
                first = row["rows"]
            parts.append(f"{engine} {first} ({cases[-1][key]:.2f}x)")
        parts.append(
            f"quadrature vs treeshap ({cases[-1]['quadrature_vs_treeshap']:.2f}x)"
        )
        print("  ".join(parts))


def plot(rows, report, path):
    """Draw speedups on shared scales so 1x has the same meaning in every panel."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    datasets = report["design"]["datasets"]
    sizes = report["design"]["sizes"]
    names = {
        "adult": "Adult",
        "cal_housing": "California Housing",
        "covtype": "Covertype",
        "fashion_mnist": "Fashion-MNIST",
    }
    styles = [
        ("TreeSHAP", "treeshap_vs_cpu", "#a0531a", "s", "--"),
        ("Quadrature", "quadrature_vs_cpu", "#006e73", "o", "-"),
    ]
    fig, axes = plt.subplots(
        len(sizes),
        len(datasets),
        squeeze=False,
        sharex=True,
        sharey=True,
        figsize=(max(9, len(datasets) * 3.5), 1.65 + len(sizes) * 2.55),
        layout="constrained",
    )
    env, design = report["environment"], report["design"]
    fig.suptitle(
        f"Metal speedup over XGBoost {env['xgboost']}  ·  {env.get('chip', env['platform'])}"
        f"  ·  {design['nthread']} CPU threads",
        fontsize=15,
        weight="semibold",
    )
    for i, size in enumerate(sizes):
        for j, dataset in enumerate(datasets):
            ax = axes[i, j]
            model = report["workloads"][f"{dataset}-{size}"]
            cases = [r for r in rows if (r["size"], r["dataset"]) == (size, dataset)]
            x = [r["rows"] for r in cases]
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.grid(axis="y", color="#dee4e7", linewidth=0.7)
            ax.axhline(1, color="#5a6870", lw=1.2)
            for label, metric, color, marker, style in styles:
                ax.plot(
                    x,
                    [r[metric] for r in cases],
                    color=color,
                    linestyle=style,
                    marker=marker,
                    ms=4,
                    lw=1.8,
                    label=label,
                )
            if i == 0:
                ax.set_title(names[dataset], pad=10, fontsize=12, weight="medium")
            if i == len(sizes) - 1:
                ax.set_xlabel("Rows per SHAP call", labelpad=7)
            if j == 0:
                ax.set_ylabel(
                    f"{model['boosting_rounds']} rounds\nDepth {model['depth']}",
                    labelpad=12,
                )
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, pad=5)
    base = axes[0, 0]
    ticks = [n for n in (1, 8, 64, 512, 10000) if min(x) <= n <= max(x)]
    if len(ticks) < 2:
        ticks = sorted({min(x), max(x)})
    base.set_xticks(ticks, [f"{n:,}" for n in ticks])
    low, high = base.get_ylim()
    ticks = [2.0**k for k in range(-8, 10) if low <= 2.0**k <= high]
    base.set_yticks(ticks, [f"{n:g}×" for n in ticks])
    handles, _ = base.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#5a6870", lw=1.2, label="XGBoost CPU (1×)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--plot", type=Path, help="Save speedup curves using Matplotlib"
    )
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        rows = validate(report)
        paths = [
            p.resolve() for p in (args.report, args.csv, args.plot) if p is not None
        ]
        if len(set(paths)) != len(paths):
            parser.error("Input, CSV and plot must use distinct paths")
        if args.csv:
            with args.csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=rows[0].keys(), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
        if args.plot:
            plot(rows, report, args.plot)
        summarize(rows)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
