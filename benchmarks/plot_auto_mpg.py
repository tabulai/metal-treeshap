"""Rebuild docs/auto-mpg.png with python3 benchmarks/plot_auto_mpg.py (requires Matplotlib)."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK = "#192c40"
MUTED = "#485e72"


def latency(seconds):
    if seconds >= 1:
        return f"{seconds:.3f} s"
    if seconds < 0.01:
        return f"{seconds * 1000:.3f} ms"
    return f"{seconds * 1000:.2f} ms"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=HERE / "results/auto_mpg_m4max_xgb_3_4_1.json"
    )
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "docs/auto-mpg.png"
    )
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    series = [
        ("cpu", f"XGBoost {data['xgboost']} CPU", "#2268ba", "o"),
        ("v0.1.0", "Original Metal v0.1.0", "#ae540e", "s"),
        ("optimized", "Fused Quadrature-TreeSHAP", "#007b62", "D"),
    ]
    rows = sorted(map(int, data["workloads"]))
    samples = [data["workloads"][str(n)]["samples_s"] for n in rows]
    times = {key: [median(s[key]) for s in samples] for key, *_ in series}

    fig = plt.figure(figsize=(11, 6), facecolor="white")
    fig.text(
        0.045,
        0.91,
        f"Auto MPG  ·  Exact TreeSHAP on {data['chip']}",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.045,
        0.845,
        f"{data['trees']} trees   ·   Maximum depth {data['params']['max_depth']}   ·   "
        f"{data['threads']} CPU threads   ·   Median of three runs after warmup",
        fontsize=12,
        color=MUTED,
    )
    ax = fig.add_axes([0.12, 0.15, 0.555, 0.63], xscale="log", yscale="log")
    ax.set_xlim(rows[0] / 1.4, rows[-1])
    ax.set_ylim(0.000075, 10)
    ax.set_xticks(rows, [f"{n:,}" for n in rows])
    ax.set_yticks(
        [0.0001, 0.001, 0.01, 0.1, 1, 10],
        ["0.1 ms", "1 ms", "10 ms", "100 ms", "1 s", "10 s"],
    )
    ax.minorticks_off()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=11, colors=MUTED)
    ax.grid(color="#dce4eb", lw=0.8)
    ax.set_xlabel("Rows explained", fontsize=12, labelpad=11, color=INK)
    ax.set_ylabel("Time per batch", fontsize=12, labelpad=10, color=INK)

    for key, label, color, marker in series:
        for n, sample in zip(rows, samples):
            ax.plot(
                [n] * len(sample[key]),
                sample[key],
                "o",
                color=color,
                ms=5,
                alpha=0.4,
                clip_on=False,
            )
        ax.plot(
            rows,
            times[key],
            color=color,
            marker=marker,
            ms=8,
            lw=2.5,
            clip_on=False,
            markeredgecolor="white",
            zorder=3,
        )
        for n, seconds in zip(rows[:-1], times[key]):
            ax.annotate(
                latency(seconds),
                (n, seconds),
                xytext=(11, -2),
                textcoords="offset points",
                va="top",
                color=color,
                fontsize=11,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
            )
        last = times[key][-1]
        detail = latency(last)
        if key != "cpu":
            detail += f"  ·  {times['cpu'][-1] / last:.1f}× faster than CPU"
        ax.annotate(
            label,
            (rows[-1], last),
            xytext=(14, 3),
            textcoords="offset points",
            color=color,
            fontsize=11.5,
            weight="bold",
        )
        ax.annotate(
            detail,
            (rows[-1], last),
            xytext=(14, -13),
            textcoords="offset points",
            color=INK,
            fontsize=11,
        )

    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
