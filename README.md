# metal-treeshap

**Exact SHAP values for XGBoost models, computed on Apple GPUs.**

Compute path-dependent SHAP values on Apple Silicon with
[Quadrature-TreeSHAP](https://arxiv.org/abs/2605.04497) by default.
The original TreeSHAP kernel remains available.
Both reuse a compiled model across batches. On an M4 Max, adaptive quadrature
was **1.83–3.62× faster than the original Metal kernel** on
[six synthetic workloads](docs/performance.md) with 8,192 rows per batch.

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

Both `from_xgboost` and `from_paths` default to `algorithm="quadrature"` in
this checkout. To use the original path weight recurrence from
[GPUTreeShap](https://arxiv.org/abs/2010.13972), pass `algorithm="treeshap"`.
The same choice is available in `metal_cli` and `phase2_benchmark` with
`--algorithm treeshap`.

```python
explainer = MetalTreeExplainer.from_xgboost("model.json")  # adaptive quadrature
original = MetalTreeExplainer.from_xgboost("model.json", algorithm="treeshap")
print(explainer.quadrature_points)  # largest rule used by any path
```

The default shader chooses 1, 2, 4, 8, or 16 Gauss–Legendre points per path after
merging repeated splits. This integrates the SHAP polynomial exactly in real
arithmetic for every supported path (up to 31 distinct features). GPU operations
use FP32. Both algorithms support all three accumulation modes.
See [how it works](docs/how-it-works.md) for the degree bound and implementation.
If you supply a custom shader or metallib built before quadrature support,
rebuild it from the current source or select `treeshap`.

## Requirements

- Apple Silicon Mac (M1 or newer), macOS 13+
- Python 3.10+ and NumPy (pandas optional)
- Xcode Command Line Tools for building the wheel — the offline Metal shader
  toolchain is **not** required; kernels compile at runtime

## Installation

Install the published wheel from PyPI:

```bash
python3 -m pip install metal-treeshap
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
against XGBoost 2.0.3, 3.1.2, 3.3.0, and 3.6.0-dev.

**Introspection.** `explainer.last_timings` reports what the most recent call did
(GPU time, zero-copy state, dispatch shape); `explainer.trim_buffers()` releases the
persistent buffers a long-lived explainer retains after a peak batch.

## Execution modes

| mode | behavior | when to use |
|---|---|---|
| `atomic` *(default)* | fastest; float atomics make reruns differ at ~1e-6 | throughput |
| `deterministic` | fixed-order Kahan reduction; **bit-identical** reruns, tighter accuracy; ~1.8× the default mode's time | reproducible pipelines, caching, audits |
| `simdgroup` | SIMD pre-aggregation experiment | exploring other GPUs/models |

```python
explainer = MetalTreeExplainer.from_xgboost(model, accumulation="deterministic")
```

Advanced knobs (`rows_per_simdgroup`, `threads_per_threadgroup`,
`deterministic_scratch_mib`, `atomic_tile_rows`, `model_storage`) are keyword
arguments on the constructors; the defaults were tuned on M4 Max. The `from_paths`
constructor accepts pre-extracted path elements for non-XGBoost sources.

## Performance

The [real-data benchmark](docs/performance.md#real-datasets-and-batch-sizes)
covers four datasets, two model sizes and 15 batch sizes from 1 to 10,000 rows.
Both Metal kernels beat XGBoost CPU at every tested size on the 100-round,
depth-8 models after compilation. On the 10-round, depth-3 models, CPU was
fastest for a single row. See the [speedup curves](docs/real-batches.png)
and [full timing table](benchmarks/results/real_batches_m4max_xgb_7b151b52b.csv).

### Synthetic workloads

Median wall time per 8,192-row batch on an Apple M4 Max. XGBoost 3.6.0-dev
(`7b151b52b`) ran `pred_contribs=True` on 16 CPU threads. Both Metal
algorithms used atomic accumulation on the same models and inputs.

| Workload | XGBoost CPU | Metal TreeSHAP | Metal quadrature |
|---|---:|---:|---:|
| Shallow, 200 trees × depth 4 | 70.62 ms | 5.04 ms | **2.38 ms** |
| Stress, 500 trees × depth 8 | 1,634.06 ms | 198.52 ms | **108.78 ms** |
| Wide, 256 features | 385.09 ms | 108.24 ms | **55.57 ms** |
| Multiclass, 8 classes | 1,116.33 ms | 251.22 ms | **129.79 ms** |
| Deep, 50 trees × depth 12 | 1,556.43 ms | 733.93 ms | **282.26 ms** |
| Depth 24, 16 trees | 420.94 ms | 508.02 ms | **140.78 ms** |

These measurements exclude model setup and DMatrix creation. Timing varies with
batch size, tree shape and hardware. See the [benchmark methodology and reproduction
commands](docs/performance.md) and [raw results](benchmarks/results/quadrature_m4max_xgb_7b151b52b.json).

## Examples

Three executed notebooks in [`examples/`](examples/README.md): a quickstart, a paired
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
invocation instructions. See [docs/how-it-works.md](docs/how-it-works.md) for the
architecture and [RELEASING.md](RELEASING.md) for the release process.

## License and attribution

Apache-2.0. This project is a port of NVIDIA's
[GPUTreeShap](https://github.com/rapidsai/gputreeshap) and retains its algorithmic
structure (see [NOTICE](NOTICE)). The TreeSHAP algorithm is due to Lundberg, Erion &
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
