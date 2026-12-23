# metal-treeshap

**Exact SHAP values for XGBoost models, computed on Apple GPUs.**

Compute path-dependent SHAP values on Apple Silicon with
[Quadrature-TreeSHAP](https://arxiv.org/abs/2605.04497) by default.
The original TreeSHAP kernel remains available. Both reuse a compiled model
across batches.

On an Apple M4 Max, the default Metal implementation was **32.7× faster**
than stock XGBoost 3.4.1 on 16 CPU threads at 8,192 rows per call.
That's the geometric mean across [eight real-data models](#how-batch-size-affects-speedup).
The CPU was faster on all four small models at one row per call.

```python
from metal_treeshap import MetalTreeExplainer

explainer = MetalTreeExplainer.from_xgboost("model.json")  # compile once
phis = explainer.shap_values(X)                            # explain many, fast
```

The NumPy result has one column per feature plus a final bias column. Each row
sums to the model's raw margin within floating-point error. Single-output models
return `(rows, features + 1)` and multiclass models return
`(rows, classes, features + 1)`.

## Choosing an algorithm

Since version 0.2.0, `from_xgboost` and `from_paths` default to
`algorithm="quadrature"`. To use the original path weight recurrence from
[GPUTreeShap](https://arxiv.org/abs/2010.13972), pass `algorithm="treeshap"`.
The same choice is available in `metal_cli` and `phase2_benchmark` with
`--algorithm treeshap`.

```python
explainer = MetalTreeExplainer.from_xgboost("model.json")  # adaptive quadrature
original = MetalTreeExplainer.from_xgboost("model.json", algorithm="treeshap")
print(explainer.quadrature_points)  # maximum order for direct path integration
```

For atomic quadrature, `tree_kernel="auto"` chooses between two GPU kernels
using the model and batch size. The fused kernel handles many short batches.
The compact kernel encodes split comparisons in 16 bits and can process up
to four rows per lane. Both integrate the SHAP polynomial exactly in real
arithmetic for up to 31 distinct features per path. The GPU uses FP32.

```python
explainer.shap_values(X)
print(explainer.last_timings["tree_kernel"])  # fused, compact, pathwise or none
```

To select a kernel explicitly, pass `tree_kernel="fused"` or
`tree_kernel="compact"` to either constructor, or use `--tree-kernel` in
the native tools. Other accumulation modes integrate individual paths.
See [how it works](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/how-it-works.md#choosing-a-tree-program) for fallback
behavior and the quadrature rules. Rebuild older custom shaders or metallibs
from current source to use both kernels.

## Requirements

- Apple Silicon Mac (M1 or newer), macOS 13+
- Python 3.10+ and NumPy (pandas optional)
- Xcode Command Line Tools for building the wheel — the offline Metal shader
  toolchain is **not** required; kernels compile at runtime

## Installation

Install the published wheel from PyPI:

```bash
python3 -m pip install --upgrade metal-treeshap
```

To build the wheel from a source checkout instead:

```bash
git clone https://github.com/tabulai/metal-treeshap.git
cd metal-treeshap
python3 -m pip install build
python3 -m build --wheel
python3 -m pip install dist/metal_treeshap-*.whl
```

## Usage

`from_xgboost` accepts a live `xgboost.Booster`, an sklearn-style wrapper, a saved
JSON model path, raw JSON text/bytes (`booster.save_raw("json")`), or a parsed dict.
Loading a saved model does **not** require xgboost to be installed.

```python
import xgboost as xgb
from metal_treeshap import MetalTreeExplainer

booster = xgb.train(params, dtrain, num_boost_round=500)
explainer = MetalTreeExplainer.from_xgboost(booster)

phis = explainer.shap_values(X_test)     # also: explainer.explain(X), explainer(X)
assert phis.shape == (len(X_test), X_test.shape[1] + 1)
```

**Inputs.** NumPy arrays and pandas DataFrames are accepted; any numeric dtype and
memory layout is converted as needed. DataFrame columns are consumed **by position** —
pass them in training order. `NaN` means missing and routes exactly as XGBoost routes
it; pandas nullable values (`pd.NA`) and masked arrays convert to `NaN`. Complex input
is rejected rather than silently truncated.

**Works with the `shap` package.** Wrap the output in a `shap.Explanation` and every
standard plot works, drawn from GPU-computed values:

```python
import shap

explanation = shap.Explanation(
    values=phis[:, :-1], base_values=phis[:, -1], data=X_test,
    feature_names=feature_names,
)
shap.plots.beeswarm(explanation)
```

**Supported models.** XGBoost `gbtree` and `dart` boosters (including the XGBoost 3.4+ dropout layout),
`num_parallel_tree` ≥ 1, missing values, and exactly these objectives — each link
verified end-to-end against `pred_contribs`: `reg:squarederror`,
`reg:squaredlogerror`, `reg:absoluteerror`, `reg:quantileerror`,
`reg:pseudohubererror`, `binary:logitraw`, `binary:hinge`, `multi:softmax`,
`multi:softprob`, `binary:logistic`, `reg:logistic`, `count:poisson`, `reg:gamma`,
`reg:tweedie`. Anything else — survival, ranking, multi-target, categorical splits —
is **rejected with a clear error** rather than silently mis-attributed. Verified
against XGBoost 2.0.3, 3.1.2, 3.3.0, 3.4.1, and 3.6.0-dev.

**Introspection.** `explainer.last_timings` reports what the most recent call did
(GPU time, zero-copy state, dispatch shape); `explainer.trim_buffers()` releases the
persistent buffers a long-lived explainer retains after a peak batch.

## Execution modes

| mode | behavior | when to use |
|---|---|---|
| `atomic` *(default)* | fastest; float atomics make reruns differ at ~1e-6 | throughput |
| `deterministic` | fixed-order Kahan reduction; **bit-identical** reruns, tighter accuracy, but [much slower](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/performance.md#tuning) on large models | reproducible pipelines, caching, audits |
| `simdgroup` | SIMD pre-aggregation experiment | exploring other GPUs/models |

```python
explainer = MetalTreeExplainer.from_xgboost(model, accumulation="deterministic")
```

Advanced knobs (`rows_per_simdgroup`, `threads_per_threadgroup`,
`deterministic_scratch_mib`, `atomic_tile_rows`, `model_storage`) are keyword
arguments on the constructors; the defaults were tuned on M4 Max. The `from_paths`
constructor accepts pre-extracted path elements for non-XGBoost sources.

## Performance

On an Apple M4 Max, automatic dispatch beat the [previous fused version](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/performance.md#adaptive-kernel-dispatch)
in **66 of 70** paired cases. Across 14 models it was **1.05×** as fast at
one row and **1.22×** at 8,192 rows. All 14 improved at 8,192 rows.
The largest slowdown in this run was 1.1%.

The CPU comparisons below used stock XGBoost 3.4.1
(`predict(pred_contribs=True)`, 16 CPU threads). Each comparison used
the same model and input rows across implementations. Times include output
allocation and exclude training, model compilation, DMatrix creation and warmup.

### Auto MPG with 400 trees

At 64,000 rows, Quadrature-TreeSHAP took **6.417 ms** per call.
It was **33.8× faster** than the
[original Metal implementation in v0.1.0](https://github.com/tabulai/metal-treeshap/blob/v0.1.0/shaders/treeshap.metal)
(217.08 ms) and **716.7× faster** than XGBoost CPU (4.599 s).
Auto mode selected the fused kernel at 392 rows and the compact kernel at
8,000 and 64,000 rows.

![Auto MPG median times for XGBoost CPU, original Metal and adaptive quadrature. Adaptive quadrature took 0.459 ms, 0.826 ms and 6.417 ms at 392, 8,000 and 64,000 rows.](https://raw.githubusercontent.com/tabulai/metal-treeshap/v0.2.0/docs/auto-mpg.png)

We followed the [original Auto MPG notebook](https://github.com/tunguz/TabularBenchmarks/blob/52cfeae9d433ec0d1d0f4cfdbdf944761e405c3e/datasets/auto/scripts/auto_shap_cpu_vs_gpu.ipynb)
and trained the shared model with XGBoost 3.1.2 on 314 rows. The smallest
batch combines those rows with the 78 test rows. We repeated the 392 rows
to fill the two larger batches.

Both axes use logarithmic scales. The lines connect median times from
three interleaved runs after one warmup per implementation. The speedups
are ratios of those medians within this run. See the
[raw timings](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/benchmarks/results/auto_mpg_m4max_xgb_3_4_1.json) and
[instructions to reproduce the chart](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/performance.md#reproducing-auto-mpg).

### Stock XGBoost 3.4.1 vs Metal at 8,192 rows

We reused the saved models and held-out inputs from the previous CPU
benchmark. On the four models with 100 boosting rounds and a maximum
depth of 8, automatic dispatch achieved a **106.09×** geometric mean speedup.

| Dataset | CPU (16 threads) | Adaptive Metal | Speedup |
|---|---:|---:|---:|
| Adult | 335.09 ms | 3.91 ms | **85.17×** |
| California Housing | 731.07 ms | 5.48 ms | **133.21×** |
| Covertype | 1,877.90 ms | 20.40 ms | **92.13×** |
| Fashion-MNIST | 2,518.62 ms | 22.44 ms | **121.20×** |

Times are medians. We divided CPU time by Metal time within each pair
and took the median of those ratios, so the reported speedups can differ
from the ratios of the displayed times. [Call order affected latency](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/performance.md#how-the-cpu-comparisons-were-measured),
especially on Fashion-MNIST.

### How batch size affects speedup

Each row gives geometric mean speedups over stock XGBoost 3.4.1 across
the four datasets. Values below 1× favor CPU.

| Models | 1 row | 32 rows | 256 rows | 1,024 rows | 8,192 rows |
|---|---:|---:|---:|---:|---:|
| 10 rounds, depth 3 | 0.29× | 0.61× | 1.64× | 3.64× | 10.09× |
| 100 rounds, depth 8 | 2.98× | 10.52× | 36.17× | 60.68× | 106.09× |
| **All eight** | **0.93×** | **2.54×** | **7.71×** | **14.87×** | **32.72×** |

Metal was faster on all eight models at 1,024 and 8,192 rows. Across
the [70 paired cases](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/benchmarks/results/quadrature_cpu_m4max.csv),
including six synthetic workloads, the largest absolute difference
in a SHAP value was below 4.39e-5.

A separate [three-way sweep across 15 batch sizes](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/performance.md#real-datasets-and-batch-sizes)
trained fresh models with XGBoost 3.4.1. At 8,192 rows, adaptive quadrature
averaged **59.89×** the CPU throughput across those eight models. The models
and call order differ from the saved-model comparison above. See also the
[six synthetic workloads](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/performance.md#synthetic-workloads-versus-xgboost-341).

## Examples

Three executed notebooks in [`examples/`](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/examples/README.md): a quickstart, a paired
CPU-vs-GPU benchmark, and a tour of the execution modes and tuning knobs.

## Development

```bash
cmake -B build && cmake --build build     # portable core + Metal targets
ctest --test-dir build --output-on-failure
python3 tests/test_vs_xgboost.py build/reference_cli   # golden tests vs xgboost
```

The portable C++ core (path preprocessing, CPU reference oracle) builds and tests on
any platform; the Metal targets and differential fixture tests require Apple Silicon.
`python -m pytest` runs the importable suites; script-style suites print their own
invocation instructions. See [docs/how-it-works.md](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/docs/how-it-works.md) for the
architecture and [RELEASING.md](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/RELEASING.md) for the release process.

## License and attribution

Apache-2.0. This project is a port of NVIDIA's
[GPUTreeShap](https://github.com/rapidsai/gputreeshap) and retains its algorithmic
structure (see [NOTICE](https://github.com/tabulai/metal-treeshap/blob/v0.2.0/NOTICE)). The TreeSHAP algorithm is due to Lundberg, Erion &
Lee ([arXiv:1802.03888](https://arxiv.org/abs/1802.03888)); the GPU formulation to
Mitchell, Frank & Holmes ([arXiv:2010.13972](https://arxiv.org/abs/2010.13972)).
Apple's [metal-cpp](https://github.com/apple/metal-cpp) headers are vendored under
`third_party/`.

## Trademarks

Metal is a trademark of Apple Inc., registered in the U.S. and other countries and
regions. Other names and marks (including XGBoost) are the property of their respective
owners. These names are used solely to describe interoperability. This project is an
independent open-source work and is not affiliated with, sponsored, or endorsed by
Apple Inc. or any other trademark owner.
