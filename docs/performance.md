# Performance and reproducibility

## Optimized quadrature versus XGBoost CPU

We compared the default Metal kernel with two CPU builds on an Apple M4 Max.
The [stock 3.4.1 run](../benchmarks/results/quadrature_cpu_m4max_xgb_3_4_1.json)
used OpenMP. The [3.6.0-dev run](../benchmarks/results/quadrature_cpu_m4max_xgb_7b151b52b.json)
used XGBoost's native thread pool at [`7b151b52b`](https://github.com/dmlc/xgboost/commit/7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2).
Each run paired its own CPU and Metal timings. The two runs used identical
saved models, input rows and Metal binaries, as recorded by their hashes.

Both runs predate the [fused tree program](#faster-atomic-quadrature), so they
understate the current kernel.

The [combined CSV](../benchmarks/results/quadrature_cpu_m4max.csv) covers
all 140 cases. At 8,192 rows, geometric mean speedups across the eight
real-data models were **19.46×** against stock and **22.20×** against the
development build. These averages give each model equal weight.
For one row, both CPU builds beat Metal on all four small models. At
1,024 and 8,192 rows, Metal won on all eight real-data models.

### How the CPU comparisons were measured

- We reused the same six synthetic and eight real-data models as the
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
- All 4,368 timed outputs were checked. The largest absolute difference
  in individual attributions was 6.73e-5 or less against stock and
  6.78e-5 or less against the development build. The largest difference
  between an FP64 row sum and the raw model margin was below 6.41e-5.
  The tolerance was 1e-3. In the raw error fields, `baseline` denotes
  XGBoost CPU and `candidate` denotes Metal.

## Faster atomic quadrature

On an Apple M4 Max, the [fused tree program](how-it-works.md#fused-tree-program-in-atomic-mode)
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

Use the benchmark dependencies and XGBoost build described below. Run
from the checkout with a fresh build directory. Using a separate nanobind
domain lets both native extensions coexist in one Python process.

```bash
mkdir -p build-ab/before
git archive 0bbf1b8 | tar -x -C build-ab/before
python3 -m build --wheel --outdir "$PWD/build-ab/old-dist" build-ab/before
CXXFLAGS="-DNB_DOMAIN=metal_ab_candidate" python3 -m build --wheel --outdir build-ab/new-dist
python3 -m zipfile -e build-ab/old-dist/*.whl build-ab/old
python3 -m zipfile -e build-ab/new-dist/*.whl build-ab/new
python3 benchmarks/benchmark_quadrature_ab.py \
  --baseline build-ab/old --candidate build-ab/new --cache-dir build-ab/models \
  --rows 1,32,256,1024,8192 --rounds 8 --warmup 2 \
  --workloads shallow,stress,wide,multiclass,deep,depth24,adult-med,cal_housing-med,covtype-med,fashion_mnist-med,adult-small,cal_housing-small,covtype-small,fashion_mnist-small \
  --output build-ab/results.json
```

## Real datasets and batch sizes

The comparisons against XGBoost and original TreeSHAP below predate both the
integral cache and the fused tree program.

We measured 120 combinations of dataset, model size and batch size on an
Apple M4 Max. The XGBoost baseline was a Release build of
[3.6.0-dev at `7b151b52b`](https://github.com/dmlc/xgboost/commit/7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2)
with the native thread pool and 16 CPU threads. Both Metal implementations used
atomic accumulation and the default shared storage.

![Paired speedup curves for both Metal algorithms over XGBoost CPU, split by dataset and model size](real-batches.png)

### Results at 10,000 rows

Times are median milliseconds per call. Each speedup is the median of
within-round time ratios, so it can differ from the ratio of displayed times.

| Dataset | Trees × depth limit | CPU ms | TreeSHAP ms | Quadrature ms | TreeSHAP vs CPU | Quadrature vs CPU | Quadrature vs TreeSHAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adult | 10 × 3 | 1.934 | 0.414 | 0.288 | 4.83× | 6.76× | 1.42× |
| Adult | 100 × 8 | 344.301 | 73.562 | 36.063 | 4.69× | 9.53× | 2.04× |
| California Housing | 10 × 3 | 2.745 | 0.284 | 0.235 | 9.24× | 11.53× | 1.21× |
| California Housing | 100 × 8 | 942.323 | 91.497 | 50.380 | 10.29× | 18.58× | 1.81× |
| Covertype | 70 × 3 | 12.797 | 1.272 | 0.995 | 11.13× | 13.64× | 1.31× |
| Covertype | 700 × 8 | 2,262.078 | 513.342 | 232.205 | 4.49× | 9.61× | 1.98× |
| Fashion-MNIST | 100 × 3 | 24.903 | 8.693 | 7.969 | 2.80× | 2.97× | 1.09× |
| Fashion-MNIST | 1,000 × 8 | 4,914.538 | 1,697.214 | 521.513 | 3.00× | 9.07× | 3.09× |

### When does Metal pull ahead?

Each cell gives the smallest **tested** batch at which the median paired
speedup exceeded 1× and stayed above 1× at every larger batch. Values near
1× can change with run-to-run variation. The cutoffs apply to repeated calls
on compiled models.

| Dataset | Small TreeSHAP | Small quadrature | Medium TreeSHAP | Medium quadrature |
|---|---:|---:|---:|---:|
| Adult | 1,024 | 1,024 | 1 | 1 |
| California Housing | 1,024 | 1,024 | 1 | 1 |
| Covertype | 64 | 64 | 1 | 1 |
| Fashion-MNIST | 64 | 32 | 1 | 1 |

Both Metal implementations beat CPU in all 60 medium-model cases. At every
tested size from 16 rows onward, quadrature was also faster than original
Metal on all four medium models. On the small Fashion-MNIST model the two
Metal kernels were often close. At 32 rows the paired speedups over CPU were
0.998× and 1.035×, so the different cutoffs reflect a small timing difference.

Setup can change the choice for a one-off explanation. For example, compiling
the medium Fashion-MNIST model for quadrature took 1.14 s. A warm single-row
call then took 0.260 ms on Metal versus 5.72 ms on CPU. A single 10,000-row
call on that model saved about 4.39 s of median prediction time.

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
  call](https://github.com/dmlc/xgboost/blob/7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2/src/predictor/interpretability/shap.cc#L503-L513).
- Each block of six timed rounds uses all six execution orders in a shuffled
  sequence. There are 24 rounds through 128 rows, 12 at 256–1,024 and 6
  at 2,048–10,000. This gives 6,048 timed calls in total.
- Every timed result is checked elementwise against both other engines and
  summed in float64 against the raw prediction margin, including the bias.
  Across all batches, the largest absolute differences from CPU were
  3.27e-5 for TreeSHAP and 3.24e-5 for quadrature. The largest absolute
  sum-to-margin error for either Metal implementation was 3.33e-5 or less.

[All 120 cases in CSV](../benchmarks/results/real_batches_m4max_xgb_7b151b52b.csv)
include median latencies, speedups and max absolute errors.
[Raw JSON](../benchmarks/results/real_batches_m4max_xgb_7b151b52b.json)
includes individual timings, execution order, setup costs, version information
and dataset, input, model, library and script hashes.

### Reproducing the batch sweep

Install this checkout and the dependencies for the desired XGBoost build.
See the build flags under [Reproducing the three-way run](#reproducing-the-three-way-run).
The first run downloads any missing datasets through scikit-learn. The
summary script validates the grid, balanced orders, input hashes, medians,
speedups and errors. Matplotlib is optional if you omit `--plot`.

```bash
python3 -m pip install . scikit-learn pandas matplotlib
XGB=/path/to/xgboost
PYTHONPATH="$XGB/python-package" python3 benchmarks/benchmark_real_batches.py \
  --xgboost-source "$XGB" --nthread 16 --rounds 6 --warmup 2 \
  --output /tmp/real-batches.json
python3 benchmarks/summarize_real_batches.py /tmp/real-batches.json \
  --csv /tmp/real-batches.csv --plot /tmp/real-batches.png
```

## Synthetic workloads versus XGBoost 3.6.0-dev

An Apple M4 Max running macOS 26.6.2 processed 8,192 rows per call. XGBoost
[`7b151b52b`](https://github.com/dmlc/xgboost/commit/7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2)
was built in Release mode with its native thread pool, OpenMP off and
`nthread=16`. The CPU call used `predict(pred_contribs=True)`. Both Metal
kernels used the same trained boosters and float32 inputs with atomic
accumulation. All six workloads are synthetic, with about 3% missing values.

| Workload | Trees × max depth | Features | Max points | CPU ms | TreeSHAP ms | Quadrature ms | TreeSHAP vs CPU | Quadrature vs CPU | Quadrature vs TreeSHAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shallow | 200 × 4 | 12 | 2 | 70.62 | 5.04 | 2.38 | 13.83× | 29.58× | 2.14× |
| Stress | 500 × 8 | 12 | 4 | 1,634.06 | 198.52 | 108.78 | 8.08× | 15.09× | 1.83× |
| Wide | 400 × 6 | 256 | 4 | 385.09 | 108.24 | 55.57 | 3.54× | 6.91× | 1.95× |
| Multiclass (8 classes) | 1,200 × 6 | 32 | 4 | 1,116.33 | 251.22 | 129.79 | 4.47× | 8.60× | 1.93× |
| Deep | 50 × 12 | 32 | 8 | 1,556.43 | 733.93 | 282.26 | 2.12× | 5.45× | 2.60× |
| Depth 24 | 16 × 24 | 64 | 16 | 420.94 | 508.02 | 140.78 | 0.84× | 2.99× | 3.62× |

The [benchmark](../benchmarks/benchmark_quadrature.py) runs two warmups and
six timed rounds in this configuration. Each engine takes each position twice.
Times are median Python wall times, including output allocation. Speedups are
medians of the six within-round ratios, so dividing the displayed medians can
give slightly different numbers. Training, DMatrix construction, compilation
and first calls are recorded separately in the
[raw results](../benchmarks/results/quadrature_m4max_xgb_7b151b52b.json),
along with samples, hashes, path counts by order and errors. Small batches or
one-off explanations can spend more time on setup than on prediction.

The depth-24 model fits noise to force long paths. Of its 22,032 leaves,
4,676 have more than 16 distinct features and use 16 points. On this workload
the original Metal kernel took longer than XGBoost CPU. Adaptive quadrature
reduced its median time from 508 to 141 ms.

### Accuracy

Each timed output is checked against the other engines and its row sums against
the raw margin, including the bias. Across these six workloads the largest
absolute discrepancies from CPU were 6.30e-5 for original Metal and 6.11e-5 for
adaptive Metal (rounded up). The largest adaptive sum-to-margin error was
5.88e-5. Floating-point accumulation order affects the last digits.

XGBoost at this revision uses a
[fixed eight-point rule](https://github.com/dmlc/xgboost/blob/7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2/src/predictor/interpretability/quadrature.h#L33).
The degree bound guarantees exact integration through 16 distinct features.
A separate analytic check used a chain of 31 different features. Every split
sends 1/16 of its cover to the next node, the final leaf is 1 and all other
leaves are 0. When all splits pass, symmetry gives each feature a share of
$(1-16^{-31})/31$ and the bias is $16^{-31}$.

| Engine | Sum including bias (expected 1) | Max absolute feature error |
|---|---:|---:|
| XGBoost CPU | 0.999640815 | 1.16e-5 |
| Metal TreeSHAP | 1.000000432 | 1.39e-8 |
| Metal quadrature (16 points) | 1.000000663 | 2.14e-8 |

[The quadrature tests](../tests/test_quadrature.py) exercise this analytic
case and the boundaries where the rule changes. The [algorithm notes](how-it-works.md)
explain the guarantee and FP32 rounding.

### Reproducing the three-way run

Build and install this checkout in a Python environment with NumPy and the
Python dependencies of XGBoost. Set `XGB` to a built XGBoost source checkout
with its submodules. For the run above we used CMake flags
`-DCMAKE_BUILD_TYPE=Release -DUSE_THREADPOOL=ON -DUSE_OPENMP=OFF`.
`PYTHONPATH` selects the XGBoost package. The `--xgboost-source` flag records
the commit. Check the printed library path to verify the loaded binary.

```bash
python3 -m pip install .
XGB=/path/to/xgboost
PYTHONPATH="$XGB/python-package" python3 benchmarks/benchmark_quadrature.py \
  --xgboost-source "$XGB" --rows 8192 --rounds 6 --warmup 2 --nthread 16 \
  --output /tmp/quadrature.json
PYTHONPATH="$XGB/python-package" python3 benchmarks/check_quadrature_accuracy.py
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

Atomic quadrature of tree models runs the
[fused tree program](how-it-works.md#fused-tree-program-in-atomic-mode), which has
its own layout. `rows_per_simdgroup` and `threads_per_threadgroup` do not affect
it. They apply to the other modes, to `algorithm="treeshap"` and to paths without
common prefixes. The default is 256 rows. Atomic quadrature without a tree program
uses 16 rows for models with at most 64 bins, or 32 rows if the output has at least
4,096 values per row including biases.

- `explainer.last_timings` reports GPU time, zero-copy state, and the tiling actually
  used — measure before and after.
- `accumulation="deterministic"` buys bit-identical reruns and tighter reduction
  accuracy. Its `deterministic_scratch_mib` budget changes tiling and leaves
  the output bits unchanged. It cannot use the fused tree program. At 2,048 rows it
  took 35 to 45 times as long as atomic mode on three of the larger models above
  (stress, deep and medium Adult).
- `atomic_tile_rows` sets an upper limit for the rows per tile. The fused tree
  program picks smaller tiles by itself for models with many outputs.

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

The real-data runner trains models on OpenML-style datasets, interleaves paired
CPU/Metal calls, and records hashes, additivity, elementwise error, and exact UTC
power windows:

```bash
python3 benchmarks/benchmark_mac.py \
  --datasets adult,covtype,cal_housing,fashion_mnist \
  --sizes small,med --nrows 10000 --niter 5 --warmup 2 \
  --nthread 16 --device both --output realdata.json
```

Artifacts are schema-validated (`benchmarks/phase2_schema.json`,
`benchmarks/realdata_schema.json`); the raw archives behind the table above live under
`benchmarks/results/`.
