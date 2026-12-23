# Performance and reproducibility

## Optimized quadrature versus XGBoost CPU

We compared [adaptive Quadrature-TreeSHAP](how-it-works.md#choosing-a-tree-program)
with the stock XGBoost 3.4.1 macOS wheel on an Apple M4 Max. XGBoost used
16 CPU threads with OpenMP. The [CSV](../benchmarks/results/quadrature_cpu_m4max.csv)
covers 70 combinations of model and batch size. The [raw report](../benchmarks/results/quadrature_cpu_m4max_xgb_3_4_1.json)
includes individual timings, setup costs, accuracy checks and hashes.

At 8,192 rows, the geometric mean speedup was **32.72×** across the eight
real-data models. The four small models averaged 10.09× and the four medium
models averaged 106.09×. Each model has equal weight. On one row, CPU was
faster on all four small models and on the medium Adult model.

The [previous CPU comparison](https://github.com/tabulai/metal-treeshap/blob/c322c16e6eace20be83a05e237dc6a58f4a5d51f/docs/performance.md#optimized-quadrature-versus-xgboost-cpu)
reported 65.78× in a different session. Both CPU and GPU times varied
between runs. For example, the medium Covertype CPU median at 8,192 rows
fell from 3,070 to 1,878 ms, while the Metal median rose from 9.32 to
20.40 ms. Use the [paired GPU measurements](#adaptive-kernel-dispatch) to
compare implementations on the same machine in the same session.

This CPU comparison reused the same
14 saved models and input matrices. XGBoost [3.6.0-dev](https://github.com/dmlc/xgboost/commit/7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2)
trained those models. XGBoost 3.4.1 computed all CPU SHAP values in this run.

### How the CPU comparisons were measured

- We used the same six synthetic and eight real-data workloads as the
  [Metal comparison](#faster-atomic-quadrature) below. For each model we
  took the first 1, 32, 256, 1,024 and 8,192 rows of the same test matrix.
- The CPU used `device="cpu"` and `nthread=16` with a prepared DMatrix.
  Each pair timed `booster.predict(matrix, pred_contribs=True)` and
  `explainer.shap_values(X)` with a compiled explainer and contiguous FP32
  inputs. Python wall times include output allocation. Training, DMatrix
  creation, model compilation and two warmups per engine were excluded.
  The CSV records setup times separately.
- CPU ran first in the first pair. Each subsequent pair reversed the
  order. There were 24 pairs per model for each of the two smallest
  batches, 12 pairs each at 256 and 1,024 rows, and 6 pairs at 8,192.
  We divided CPU time by Metal time within each pair and took the
  median of those ratios for each case.
- We checked all 2,184 timed outputs against a tolerance of 1e-3 for both
  individual SHAP differences and FP64 row sums versus raw margins. The
  largest SHAP difference was below 4.39e-5. The largest Metal sum-to-margin
  error was below 5.23e-5. In the error fields, `baseline` denotes XGBoost CPU
  and `candidate` denotes Metal.

Call order mattered at 8,192 rows. On medium Fashion-MNIST, the median
Metal call took 34.00 ms in the three CPU-first pairs and 15.59 ms in
the three Metal-first pairs. Across the eight real-data models, the
geometric mean speedups for those two subsets were 25.81× and 41.84×.
The headline 32.72× uses all six pairs per model.

### Reproducing the CPU comparison

Use the [A/B benchmark's model cache](#reproducing-the-paired-run) to keep
the models fixed across runs. With an empty cache the runner trains models
using the installed version of XGBoost. Compare model and input hashes
before comparing different runs.

```bash
python3 -m pip install . 'xgboost==3.4.1' scikit-learn pandas matplotlib
python3 benchmarks/benchmark_quadrature_cpu.py --cache-dir build-ab/models \
  --output build-ab/cpu.json --csv build-ab/cpu.csv
```

### Reproducing Auto MPG

Use the [Auto MPG CSVs](https://github.com/tunguz/TabularBenchmarks/tree/52cfeae9d433ec0d1d0f4cfdbdf944761e405c3e/datasets/auto/input)
from the original notebook. The [runner](../benchmarks/benchmark_auto_mpg.py)
uses a separate training environment to preserve the original model.
The [timed run](../benchmarks/results/auto_mpg_m4max_xgb_3_4_1.json) loads that
model into stock XGBoost 3.4.1, Metal v0.1.0 and adaptive quadrature.
It repeats the combined 314 training and 78 test rows for the two larger
batches. The [plotting script](../benchmarks/plot_auto_mpg.py) shows median
latencies from three interleaved runs after one warmup per engine. Auto MPG
speedups are ratios of those medians.

| Rows | XGBoost CPU | Metal v0.1.0 | Adaptive Metal | vs CPU | vs v0.1.0 | Kernel |
|---:|---:|---:|---:|---:|---:|---|
| 392 | 28.90 ms | 6.447 ms | 0.459 ms | 62.9× | 14.03× | fused |
| 8,000 | 551.44 ms | 43.24 ms | 0.826 ms | 667.5× | 52.34× | compact |
| 64,000 | 4.599 s | 217.08 ms | 6.417 ms | 716.7× | 33.83× | compact |

Starting from the Python environment above, set `DATA` to the directory
containing `train_auto.csv` and `test_auto.csv`. Use a fresh build directory.

```bash
python3 -m pip install build
python3 -m venv build-auto/train
build-auto/train/bin/python -m pip install 'xgboost==3.1.2' pandas
build-auto/train/bin/python benchmarks/benchmark_auto_mpg.py \
  --train --data "$DATA" --model build-auto/model.json
mkdir -p build-auto/original
git archive v0.1.0 | tar -x -C build-auto/original
python3 -m build --wheel --outdir "$PWD/build-auto/v010-dist" build-auto/original
CXXFLAGS="-DNB_DOMAIN=metal_ab_candidate" python3 -m build --wheel --outdir build-auto/fused-dist
python3 -m zipfile -e build-auto/v010-dist/*.whl build-auto/v010
python3 -m zipfile -e build-auto/fused-dist/*.whl build-auto/fused
PYTHONPATH="$PWD/build-auto/v010" python3 benchmarks/benchmark_auto_mpg.py \
  --data "$DATA" --model build-auto/model.json --candidate build-auto/fused \
  --output build-auto/results.json
python3 benchmarks/plot_auto_mpg.py --input build-auto/results.json --output build-auto/chart.png
```

## Adaptive kernel dispatch

On the M4 Max, `tree_kernel="auto"` was faster than the merged version
(`c322c16`) in 66 of 70 cases. It won all 14 at 8,192 rows. The four
slowdowns were 0.2–1.1%, with the largest on the shallow synthetic model
at 1,024 rows. The geometric mean across all 70 cases was **1.109×**.

| Rows | Timed pairs per model | Auto vs merged fused | Wins vs merged | Auto vs forced compact | Models using compact |
|---:|---:|---:|---:|---:|---:|
| 1 | 120 | 1.049× | 14/14 | 1.042× | 4 |
| 32 | 120 | 1.053× | 13/14 | 1.063× | 4 |
| 256 | 48 | 1.070× | 12/14 | 1.025× | 4 |
| 1,024 | 24 | 1.162× | 13/14 | 1.040× | 9 |
| 8,192 | 24 | 1.222× | 14/14 | 1.014× | 10 |

The [merged comparison](../benchmarks/results/quadrature_ab_m4max_c322c16.json)
measures the complete change, including output reuse and the Python input
fast path. The [compact comparison](../benchmarks/results/quadrature_ab_m4max_compact.json)
uses the same code on both sides and forces the compact kernel on the
baseline. Each table entry is a geometric mean of 14 median paired speedups.
The runs are independent.

As a cross-check, we [repeated the merged comparison on the saved CPU models](../benchmarks/results/quadrature_ab_m4max_c322c16_saved.json).
Auto won 67 of 70 cases. The geometric means at 1, 32, 256, 1,024 and
8,192 rows were 1.047×, 1.045×, 1.042×, 1.140× and **1.206×**. All
14 improved at 8,192 rows. The largest slowdown was 1.8% on the deep
synthetic model at 256 rows. The CPU report hashes the saved files.
The GPU comparison hashes the JSON after reloading and serializing with
XGBoost 3.4.1, so the two sets of model hashes differ.

Auto improved on forced compact by **1.037×** overall. The choice can still
miss. On the synthetic multiclass model at 256 rows auto used fused and ran
at 0.880× the speed of compact. Call order also affected some results. At
8,192 rows on small Covertype, auto measured 1.73× when compact ran first
and 0.62× in the reverse order, with a combined median of 0.78×.
Use the constructor override to check a specific workload.

### Selection rules

The host counts non-root path elements after merging repeated features.
This work estimate is available at compile time. The thresholds below
come from a sweep of both kernels from 1 to 8,192 rows on the M4 Max.
They are heuristics and can vary in effectiveness on other chips.

| Work per row | First row count using compact |
|---|---:|
| Below 4,096 | Always fused |
| 4,096–16,383 | 2,048 |
| At least 16,384 | 512, subject to the low-order exception below |

For the last group, compact runs at every size when the direct quadrature
order is at most four and either work threshold is met (524,288 elements
total or 8,192 elements per output, including bias columns). The host
compiles both programs only when the choice depends on batch size or a
compiler declines the forest.
The median ratio of model setup times to the merged version was 1.06×.
See [how dispatch works](how-it-works.md#choosing-a-tree-program).

### Reproducing the dispatch benchmarks

The two fresh-model runs used six synthetic and eight real-data models
trained with XGBoost 3.4.1. Within each comparison, both engines used
the same models and nested input prefixes. The pair counts above override the runner's
default round count. After five warmups per engine per size, each pair
timed the same Python `shap_values` call, alternating which ran first.
The timer includes output allocation and excludes setup and validation.
For all 4,704 pairs per comparison, we checked individual SHAP values
against the other implementation and FP64 row sums against raw margins.
The maximum absolute error was below 4.30e-5 across the two fresh-model
runs and below 6.39e-5 on the saved models. Both were within the 1e-3 tolerance.

Use the [CPU environment](#reproducing-the-cpu-comparison) with `build`
installed. Build separate wheels so nanobind can load both native modules.
Use an empty cache for the first run. To repeat the saved-model cross-check,
run the merged comparison again with the [CPU model cache](#reproducing-the-cpu-comparison)
as `--cache-dir` and a separate output file.

```bash
mkdir -p build-dispatch/before
git archive c322c16 | tar -x -C build-dispatch/before
python3 -m build --wheel --outdir "$PWD/build-dispatch/old-dist" build-dispatch/before
CXXFLAGS="-DNB_DOMAIN=metal_dispatch" python3 -m build --wheel --outdir build-dispatch/dist
CXXFLAGS="-DNB_DOMAIN=metal_dispatch_alt" python3 -m build --wheel --outdir build-dispatch/alt-dist
python3 -m zipfile -e build-dispatch/old-dist/*.whl build-dispatch/old
python3 -m zipfile -e build-dispatch/dist/*.whl build-dispatch/wheel
python3 -m zipfile -e build-dispatch/alt-dist/*.whl build-dispatch/alt
run_dispatch_benchmark() {
  python3 benchmarks/benchmark_quadrature_ab.py \
    --candidate build-dispatch/wheel --cache-dir build-dispatch/models \
    --rounds-by-rows 1:120,32:120,256:48,1024:24,8192:24 --warmup 5 \
    --workloads shallow,stress,wide,multiclass,deep,depth24,adult-med,cal_housing-med,covtype-med,fashion_mnist-med,adult-small,cal_housing-small,covtype-small,fashion_mnist-small \
    "$@"
}
run_dispatch_benchmark --baseline build-dispatch/old --output build-dispatch/adaptive.json
run_dispatch_benchmark --baseline build-dispatch/alt --baseline-tree-kernel compact \
  --output build-dispatch/vscompact.json
```

## Faster atomic quadrature

In an earlier benchmark on an Apple M4 Max, the [fused tree program](how-it-works.md#choosing-a-tree-program)
delivered **2.51× throughput** over the preceding kernel with cached path
integrals (`0bbf1b8`) across 70 model and batch-size combinations. This is the
equal-weight geometric mean of the speedups below. At 8,192 rows it was
**4.91×**, and between 4.4× and 14.1× on the ten larger models.

| Model | 1 row | 32 | 256 | 1,024 | 8,192 |
|---|---:|---:|---:|---:|---:|
| Shallow | 1.17× | 1.29× | 1.64× | 1.93× | 4.40× |
| Stress | 1.04× | 1.80× | 3.23× | 5.15× | 6.20× |
| Wide | 1.20× | 1.61× | 4.19× | 7.95× | 11.80× |
| Multiclass | 1.34× | 1.90× | 5.33× | 9.23× | 11.38× |
| Deep | 1.21× | 3.10× | 6.76× | 8.93× | 10.56× |
| Depth 24 | 1.07× | 2.45× | 5.67× | 7.91× | 10.77× |
| Adult, medium | 1.09× | 1.39× | 2.28× | 3.70× | 6.51× |
| California Housing, medium | 1.02× | 1.81× | 2.83× | 4.47× | 6.74× |
| Covertype, medium | 1.11× | 1.92× | 5.15× | 7.69× | 9.60× |
| Fashion-MNIST, medium | 0.94× | 3.53× | 9.37× | 12.90× | 14.10× |
| Adult, small | 1.09× | 1.19× | 1.14× | 1.14× | 1.04× |
| California Housing, small | 1.09× | 1.19× | 1.16× | 1.17× | 1.03× |
| Covertype, small | 1.08× | 1.17× | 0.94× | 1.03× | 1.13× |
| Fashion-MNIST, small | 1.11× | 1.05× | 1.06× | 1.34× | 1.60× |
| **Geometric mean** | 1.11× | 1.69× | 2.80× | 3.85× | 4.91× |

Small calls gain little, because dispatch and output allocation take up most of
their time. Two of the 70 cases were about 6% slower: one row on the medium
Fashion-MNIST model and 256 rows on the small Covertype model. A lane of the
fused kernel is a row, so a single row uses one lane of every SIMD-group.

These are medians of eight paired baseline / optimized wall-time ratios.
Each pair times the same Python `shap_values` call, including output
allocation, on the same contiguous FP32 input. Both wheels used their
default settings and atomic quadrature. The run alternated which
wheel went first after two untimed calls per wheel and batch size. Each
wheel loaded its own shader and native extension. The 14 models consist
of six synthetic cases and two sizes of each of the four real datasets
described below. The [raw report](../benchmarks/results/quadrature_ab_m4max_0bbf1b8.json)
records individual samples, call order, hashes, model setup and errors.

Training and model compilation are outside the timers. Compiling a model took
about as long as before. The shader has more entry points, which added 110 to
140 ms the first time macOS compiled it.

Every timed result was checked elementwise against its paired result
and summed in FP64 against XGBoost 3.4.1 raw margins.
The maximum absolute difference between wheels was 7.68e-5. The largest
sum-to-margin error was 4.46e-5, compared with 6.61e-5 for the baseline. The
acceptance limit was 1e-3 for each check.

An [earlier run](../benchmarks/results/quadrature_ab_m4max_cc8b0ce.json) of the
same design measured the baseline above against `cc8b0ce`, which integrated
every path on the GPU. The cached integrals were 1.63× faster on average.

### Reproducing the paired run

Use the [CPU comparison environment](#reproducing-the-cpu-comparison) and
install `build`. Run from the checkout with a fresh build directory. Using a separate nanobind
domain lets both native extensions coexist in one Python process.

```bash
mkdir -p build-ab/before
git archive 0bbf1b8 | tar -x -C build-ab/before
mkdir -p build-ab/after
git archive c322c16 | tar -x -C build-ab/after
python3 -m build --wheel --outdir "$PWD/build-ab/old-dist" build-ab/before
CXXFLAGS="-DNB_DOMAIN=metal_ab_candidate" python3 -m build --wheel --outdir "$PWD/build-ab/new-dist" build-ab/after
python3 -m zipfile -e build-ab/old-dist/*.whl build-ab/old
python3 -m zipfile -e build-ab/new-dist/*.whl build-ab/new
python3 benchmarks/benchmark_quadrature_ab.py \
  --baseline build-ab/old --candidate build-ab/new --cache-dir build-ab/models \
  --rows 1,32,256,1024,8192 --rounds 8 --warmup 2 \
  --workloads shallow,stress,wide,multiclass,deep,depth24,adult-med,cal_housing-med,covtype-med,fashion_mnist-med,adult-small,cal_housing-small,covtype-small,fashion_mnist-small \
  --output build-ab/results.json
```

## Real datasets and batch sizes

This separate three-way sweep trained fresh models with stock XGBoost 3.4.1
and measured 120 combinations of dataset, model size and batch size on the
same M4 Max. The CPU used 16 OpenMP threads. Both Metal algorithms used
atomic accumulation and the default shared storage. The TreeSHAP column
uses `algorithm="treeshap"` from the same wheel as adaptive quadrature.

At 8,192 rows, adaptive quadrature averaged **59.89×** the CPU throughput
across these eight models (geometric mean). The four small models used the
fused kernel and averaged 12.09×. The four medium models used compact and
averaged 296.58×. These models and inputs match the [dispatch benchmarks](#adaptive-kernel-dispatch).
The [two-way CPU benchmark](#optimized-quadrature-versus-xgboost-cpu)
used different saved models and a different call order.

![Paired speedup curves for both Metal algorithms over XGBoost CPU, split by dataset and model size](real-batches.png)

### Results at 10,000 rows

Times are median milliseconds per call. Each speedup is the median of
within-round time ratios, so it can differ from the ratio of displayed times.

| Dataset | Trees × depth limit | CPU ms | TreeSHAP ms | Quadrature ms | TreeSHAP vs CPU | Quadrature vs CPU | Quadrature vs TreeSHAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adult | 10 × 3 | 2.800 | 1.352 | 0.332 | 2.03× | 8.71× | 4.99× |
| Adult | 100 × 8 | 429.167 | 76.758 | 1.575 | 5.70× | 298.18× | 51.41× |
| California Housing | 10 × 3 | 3.045 | 0.801 | 0.325 | 3.48× | 10.99× | 3.12× |
| California Housing | 100 × 8 | 810.780 | 92.991 | 4.067 | 9.64× | 339.39× | 34.59× |
| Covertype | 70 × 3 | 18.225 | 4.771 | 0.805 | 3.82× | 22.39× | 5.88× |
| Covertype | 700 × 8 | 2,915.538 | 606.431 | 21.105 | 4.81× | 150.06× | 31.46× |
| Fashion-MNIST | 100 × 3 | 29.544 | 20.910 | 3.291 | 1.44× | 9.98× | 4.92× |
| Fashion-MNIST | 1,000 × 8 | 3,400.553 | 1,444.228 | 34.427 | 2.35× | 99.91× | 42.49× |

### When does Metal pull ahead?

Each cell gives the smallest **tested** batch at which the median paired
speedup exceeded 1× and stayed above 1× at every larger batch. Values near
1× can change with run-to-run variation. The cutoffs apply to repeated calls
on compiled models.

| Dataset | Small TreeSHAP | Small quadrature | Medium TreeSHAP | Medium quadrature |
|---|---:|---:|---:|---:|
| Adult | 4,096 | 512 | 1 | 1 |
| California Housing | 2,048 | 512 | 1 | 1 |
| Covertype | 512 | 64 | 1 | 1 |
| Fashion-MNIST | 512 | 32 | 32 | 1 |

Adaptive quadrature beat CPU in 60 of 60 medium-model cases and
31 of 60 small-model cases. It beat the original Metal algorithm
in 118 of 120 cases. The two exceptions were single-row calls on the
medium Adult and California Housing models.

Setup can change the choice for a one-off explanation. Compiling the
medium Fashion-MNIST model for quadrature took 1.38 s. A warm single-row
call took 0.426 ms on Metal versus 4.33 ms on CPU. At 10,000 rows,
the difference in median prediction time was 3.37 s.

### Measurement design

- The batch sizes are all powers of two from 1 through 8,192, plus 10,000.
  A seeded permutation sets aside 10,000 rows from each dataset before training.
  All three engines use identical prefixes of this holdout across both model
  sizes. The Fashion-MNIST split is random across the combined OpenML data.
- [Adult v1](https://www.openml.org/d/179) has 14 features. Categorical columns
  use ordinal codes with missing values preserved. California Housing has 8
  features, Covertype has 54 and [Fashion-MNIST](https://www.openml.org/d/40996)
  has 784. The latter two models have 7 and 10 output classes respectively.
- The small models use 10 boosting rounds with a depth limit of 3. Medium
  models use 100 rounds with a depth limit of 8. Each class adds a tree per
  round. All use `hist` and `eta=0.01`. These models need at most 4 integration
  points. The deeper synthetic workloads below exercise the 8- and 16-point rules.
- The timer covers one Python call and output allocation. The CPU reuses a
  prepared DMatrix for `predict(pred_contribs=True)`. Each Metal explainer
  reuses a compiled model for `shap_values` on contiguous float32 inputs.
  Training, DMatrix creation, model compilation and two warmups per batch
  are outside the timer. XGBoost still [prepares tree statistics on each
  call](https://github.com/dmlc/xgboost/blob/6fe8c547bdd21c73e4555d85b087d9260595d30d/src/predictor/interpretability/shap.cc#L551-L572).
- Each block of six timed rounds uses all six execution orders in a shuffled
  sequence. There are 24 rounds through 128 rows, 12 at 256–1,024 and 6
  at 2,048–10,000. This gives 6,048 timed calls in total.
- Every timed result is checked elementwise against both other engines and
  summed in float64 against the raw prediction margin, including the bias.
  Across all batches, the largest absolute differences from CPU were
  below 3.56e-5 for TreeSHAP and 4.77e-6 for adaptive quadrature. The largest
  absolute sum-to-margin error for either Metal algorithm was below 3.58e-5.

[All 120 cases in CSV](../benchmarks/results/real_batches_m4max_xgb_3_4_1.csv)
include median latencies, speedups, the selected kernel and max absolute errors.
[Raw JSON](../benchmarks/results/real_batches_m4max_xgb_3_4_1.json)
includes individual timings, execution order, setup costs, version information
and dataset, input, model, library and script hashes.

### Reproducing the batch sweep

The first run downloads any missing datasets through scikit-learn. The
summary script validates the grid, balanced orders, input hashes, medians,
speedups and errors. Matplotlib is optional if you omit `--plot`.

```bash
python3 -m pip install . 'xgboost==3.4.1' scikit-learn pandas matplotlib
python3 benchmarks/benchmark_real_batches.py --nthread 16 --rounds 6 --warmup 2 \
  --output /tmp/real-batches.json
python3 benchmarks/summarize_real_batches.py /tmp/real-batches.json \
  --csv /tmp/real-batches.csv --plot /tmp/real-batches.png
```

## Synthetic workloads versus XGBoost 3.4.1

On the same M4 Max, we trained and explained six models using stock XGBoost
3.4.1 with 16 CPU threads and 8,192 rows per call. We timed
`predict(pred_contribs=True)` and both Metal algorithms on the same trained
boosters and float32 inputs. Metal used atomic accumulation. All six
workloads are synthetic, with about 3% missing values.

| Workload | Trees × max depth | Features | Max points | CPU ms | TreeSHAP ms | Quadrature ms | TreeSHAP vs CPU | Quadrature vs CPU | Quadrature vs TreeSHAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shallow | 200 × 4 | 12 | 2 | 76.40 | 11.60 | 0.48 | 6.48× | 156.92× | 23.92× |
| Stress | 500 × 8 | 12 | 4 | 1,783.56 | 206.07 | 4.76 | 8.87× | 375.60× | 44.30× |
| Wide | 400 × 6 | 256 | 4 | 525.84 | 123.05 | 1.62 | 4.53× | 320.39× | 69.40× |
| Multiclass (8 classes) | 1,200 × 6 | 32 | 4 | 1,566.51 | 298.19 | 4.93 | 5.22× | 319.60× | 64.87× |
| Deep | 50 × 12 | 32 | 8 | 1,943.29 | 829.11 | 14.50 | 2.35× | 138.30× | 58.47× |
| Depth 24 | 16 × 24 | 64 | 16 | 464.73 | 633.04 | 8.86 | 0.70× | 52.04× | 73.90× |

The [benchmark](../benchmarks/benchmark_quadrature.py) runs two warmups and
six timed rounds in this configuration. Each engine takes each position twice.
Times are median Python wall times, including output allocation. Speedups are
medians of the six within-round ratios, so dividing the displayed medians can
give slightly different numbers. Training, DMatrix construction, compilation
and first calls are recorded separately in the
[raw results](../benchmarks/results/quadrature_m4max_xgb_3_4_1.json),
along with samples, hashes, path counts by order and errors. Small batches or
one-off explanations can spend more time on setup than on prediction.

The depth-24 model fits noise to force long paths. Of its 22,031 leaves,
4,675 have more than 16 distinct features. On this workload the original
Metal algorithm took 633.04 ms and automatic quadrature took 8.86 ms.

### Accuracy

We checked each timed output against the other engines and compared its
row sums, including bias, with the raw margin. Across all six workloads
the largest absolute discrepancies from CPU were below 5.87e-5 for
original Metal and 3.06e-5 for adaptive quadrature. The largest
quadrature sum-to-margin error was below 3.31e-5.

XGBoost at this revision uses a
[fixed eight-point rule](https://github.com/dmlc/xgboost/blob/6fe8c547bdd21c73e4555d85b087d9260595d30d/src/predictor/interpretability/quadrature.h#L19).
The degree bound guarantees exact integration through 16 distinct features.
A separate [untimed analytic check](../benchmarks/check_quadrature_accuracy.py)
used a chain of 31 different features. Every split
sends 1/16 of its cover to the next node, the final leaf is 1 and all other
leaves are 0. When all splits pass, symmetry gives each feature a share of
$(1-16^{-31})/31$ and the bias is $16^{-31}$.

| Engine | Sum including bias (expected 1) | Max absolute feature error |
|---|---:|---:|
| XGBoost 3.4.1 CPU | 0.949172864 | 1.64e-3 |
| Metal TreeSHAP | 1.000000432 | 1.39e-8 |
| Metal quadrature (auto or fused) | 1.000000086 | 2.76e-9 |
| Metal quadrature (compact) | 0.999999728 | 1.59e-8 |

For this constructed tree, the XGBoost CPU sum fell short of the raw
prediction by about 0.051. The reference here is the analytic result.
The timed benchmarks above measured agreement with CPU on other models.

[The quadrature tests](../tests/test_quadrature.py) exercise this analytic
case and the boundaries where the rule changes. The [algorithm notes](how-it-works.md)
explain the guarantee and FP32 rounding.

### Reproducing the three-way run

```bash
python3 -m pip install . 'xgboost==3.4.1'
python3 benchmarks/benchmark_quadrature.py --rows 8192 --rounds 6 --warmup 2 \
  --nthread 16 --output /tmp/quadrature.json
python3 benchmarks/check_quadrature_accuracy.py
```

## Historical results with XGBoost 3.1.2

These earlier measurements used the original Metal algorithm and a different
CPU implementation. Compare ratios only within the same run.

Sustained, paired, randomized A/B measurements on an Apple M4 Max (macOS 26), against
16-thread XGBoost 3.1.2 `pred_contribs` on identical models and inputs:

| workload | shape | XGBoost CPU | Metal (atomic) | speedup |
|---|---|---|---|---|
| stress | 500 trees × depth 8, 12 features, 8,192 rows | 8.31 s | 0.449 s | **18.5×** |
| wide | 256 features | 3.06 s | 0.213 s | **14.4×** |
| multiclass | 8 classes | 9.27 s | 0.594 s | **15.6×** |

In this run the deterministic mode (bit-repeatable output) took ~1.8× the atomic mode's time
on the stress workload and much closer on wide/multiclass models, whose many output
cells keep its reducer parallel.

Smaller models at batch-scoring volume can measure far higher ratios — the executed
[examples](../examples/README.md) notebooks show 20–80× on lighter ensembles — because
CPU cost scales with rows × trees × depth² while the GPU stays latency-bound longer.

**These are measurements, not guarantees.** They are specific to the device, the
thermal state, and the workload shape.

### Methodology for the earlier measurements

Two lessons this repository learned the hard way, both baked into its harnesses:

1. **Pair and interleave, or your ratios lie.** Reruns of the *same* CPU baseline on
   byte-identical inputs have measured 31–35% apart across sessions (clocks, thermal
   state, background load), and GPU clocks drift within a sustained run. Each
   earlier benchmark runs the engines back-to-back in randomized order inside each
   iteration, so drift hits all engines equally. Only paired, same-session ratios are
   treated as meaningful; absolute numbers from different sessions are never compared.
2. **Burst numbers overstate.** Short idle-machine runs ride boosted clocks; the
   figures above come from sustained runs. Where a burst figure is quoted anywhere in
   this repository, it is labeled as such.

Additional hygiene: one warmup per configuration; medians reported with raw samples
retained; `DMatrix` construction excluded from CPU timings; elementwise CPU↔GPU
agreement asserted (≤1e-3 gate, ~1e-5 observed) in the same run that produces any
timing; deterministic runs additionally assert one output hash per configuration.

## Tuning

The defaults use atomic accumulation, 256-thread threadgroups, shared model
storage and row tiles sized by the library. These choices were measured on an
M4 Max.

Atomic quadrature of tree models uses a
[tree program](how-it-works.md#choosing-a-tree-program) with its own layout.
`rows_per_simdgroup` and `threads_per_threadgroup` do not affect it. They apply to the other modes, to `algorithm="treeshap"` and to paths without
common prefixes. The default is 256 rows. Atomic quadrature without a tree program
uses 16 rows for models with at most 64 bins, or 32 rows if the output has at least
4,096 values per row including biases.

- `explainer.last_timings` reports GPU time, zero-copy state, and the tiling actually
  used. Check `tree_kernel` for the selected program.
- `accumulation="deterministic"` buys bit-identical reruns and tighter reduction
  accuracy. Its `deterministic_scratch_mib` budget changes tiling and leaves
  the output bits unchanged. It cannot use the fused tree program. At 2,048 rows it
  took 35 to 45 times as long as atomic mode on three of the larger models above
  (stress, deep and medium Adult).
- `atomic_tile_rows` sets an upper limit for the rows per tile. Both programs
  can pick smaller tiles for models with many outputs.

## Reproducing the earlier benchmarks

The persistent benchmark defaults to quadrature. To reproduce the earlier
measurements with the original algorithm, pass `--algorithm treeshap`.

```bash
python3 benchmarks/phase2_workloads.py stress /tmp/mts-bench/stress --force
python3 benchmarks/phase2_run.py build/phase2_benchmark /tmp/mts-bench/stress \
  --algorithm treeshap \
  --kernel shaders/treeshap.metal --output /tmp/mts-bench/results.json \
  --rows-per-simdgroup 256,1024 --threads-per-threadgroup 64,256 \
  --accumulations atomic,simdgroup,deterministic --rounds 3
```

### Resampled training rows

We also reran the [original real-data runner](../benchmarks/benchmark_mac.py)
with stock XGBoost 3.4.1 and automatic Metal dispatch. It trains on each full
dataset and samples 10,000 training rows with replacement. Each case uses
two warmups and five interleaved calls per engine. The [eight results](../benchmarks/results/realdata_m4max_xgb_3_4_1.json)
report ratios of median times. We kept them separate from the held-out
comparisons above.

```bash
python3 benchmarks/benchmark_mac.py \
  --datasets adult,covtype,cal_housing,fashion_mnist \
  --sizes small,med --nrows 10000 --niter 5 --warmup 2 \
  --nthread 16 --device both --output realdata.json
```

Artifacts are schema-validated (`benchmarks/phase2_schema.json`,
`benchmarks/realdata_schema.json`); the raw archives behind the table above live under
`benchmarks/results/`.
