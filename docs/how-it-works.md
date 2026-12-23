# How metal-treeshap works

Metal TreeSHAP computes first-order, path-dependent
[TreeSHAP](https://arxiv.org/abs/1802.03888) contributions. The default
`algorithm="quadrature"` integrates leaf polynomials. With atomic accumulation,
the host chooses a tree program for the model and batch size. Select
`algorithm="treeshap"` to use the original path weight recurrence.

## The pipeline

```
xgboost model (or saved .json) ──tools/extract_paths.py──► paths + per-group intercepts
                                             │  Preprocess() [host, portable, validated]
                                             ▼
                              dedup → validate → BFD bin-pack → sort → segments (+fp64 bias)
                                             │
                    ┌────────────────────────┴──────────────────────┐
                    ▼ (any platform)                                ▼ (Apple Silicon)
        reference/reference_shap.h                       shaders/treeshap.metal
        scalar CPU oracle, fp64/fp32 accum,              atomic/SIMD/deterministic kernels,
        shuffled-order mode                              compiled-model host (persistent buffers)
                    │                                                │
                    └──────── numerically matched phis ─────────────┘
```

## Path decomposition

TreeSHAP's insight is that a tree's SHAP values decompose over its **root-to-leaf
paths**: each unique path contributes independently, weighted by how the explained row
and the "background" cover distribution flow through it. `tools/extract_paths.py`
walks the raw XGBoost JSON model (never the text dump) and emits one element per
(path, feature) edge: the split interval `[lower, upper)`, the missing-value routing
flag, the cover-derived `zero_fraction`, and the leaf value. It reads the
authoritative `tree_info` group mapping, DART `weight_drop` across XGBoost versions, and vector
base scores, and converts intercepts to margin space through an empirically verified
per-objective link table — unknown objectives are rejected, never guessed.

## Host preprocessing (portable C++)

`include/metal_treeshap/preprocess.h` implements
[GPUTreeShap](https://arxiv.org/abs/2010.13972) preprocessing in C++20.
The CPU performs these steps once per model.

1. **Deduplicate** repeated features along a path (intersect intervals, multiply
   fractions).
2. **Validate twice** — raw checks *before* dedup (merging can launder malformed
   input: duplicate roots collapse, invalid fractions can multiply into valid ones)
   and structural checks after. Anything that could reach out-of-bounds GPU indexing
   is rejected here.
3. **Bin-pack** variable-length paths into 32-lane bins (best-fit decreasing), so one
   GPU SIMD-group processes a full bin. Max path length is 32 (root + depth 31).
4. **Sort** elements so each bin's paths are contiguous, and compute per-group bias
   in fp64.

## Original TreeSHAP

One SIMD-group (32 lanes, one per path element) evaluates a bin against a bank of
rows. The two TreeSHAP recurrences — *extend*, which builds permutation weights down
the path, and *unwind*, which each lane applies for its own feature — run
cooperatively via lane shuffles, exactly like the CUDA warp version but expressed
with Metal `simd_shuffle` and a sorted-contiguity trick replacing CUDA's labeled
partitions. NaN routing uses an integer bit test so the fast-math compiler can never
fold it away, and `+inf` explicitly follows the branch XGBoost would take.

## Adaptive Quadrature-TreeSHAP

The quadrature kernels evaluate the leaf polynomial in equations 7–10 of
[Wettenstein, Mitchell and Yu](https://arxiv.org/abs/2605.04497). For a leaf value $v$, let $z_j$
be the product of cover fractions for feature $j$ and let $o_j$ be 1 if the
row satisfies every split on that feature, or 0 otherwise. The contribution
of this path to feature $i$ is

$$
\phi_i = v(o_i-z_i)\int_0^1 \prod_{j\ne i} ((1-t)z_j + t o_j)\,dt.
$$

With $d$ distinct features the integrand has degree at most $d-1$. A $q$-point
Gauss–Legendre rule integrates polynomials through degree $2q-1$, so $2q \ge d$
suffices. This guarantee holds in real arithmetic. FP32 products and sums
still round.

### Choosing a tree program

A binary tree with $L$ leaves has $L-1$ splits. Evaluating each leaf path
separately repeats the splits near the root. For atomic quadrature,
[`tree_program.h`](../include/metal_treeshap/tree_program.h) reconstructs shared
prefixes from the original paths and compiles instructions and lookup tables
once per model. The packed paths remain available for direct evaluation.

The default `tree_kernel="auto"` estimates work from the number of non-root
path elements after merging repeated features, the quadrature order and the
output width. Small models favor `fused`. Large models with low orders can use
`compact` even for one row. When the choice depends on batch size, the host
precompiles both programs. Each call selects one using the row count capped by
`atomic_tile_rows` if set. The choice holds through the last partial tile.
The thresholds are in [the host's `CompactCrossover()`](../src/metal_host.hpp).

Pass `tree_kernel="fused"` or `tree_kernel="compact"` to `from_xgboost` or
`from_paths` to request only that program. Auto mode can use the other
program if one fails to fit.
If no requested program fits, the host integrates paths directly. This can
happen when reconstruction adds more splits than the packed paths contain,
or when an index, stack or table exceeds the kernel's limits. Other algorithms
and accumulation modes ignore this option.

After a call, `explainer.last_timings["tree_kernel"]` reports `"fused"`,
`"compact"` or `"pathwise"`. Empty inputs and bias-only models report `"none"`.

### How both programs walk a tree

Let $f_j(t)=(1-t)z_j+t o_j$, where $z_j$ and $o_j$ cover the splits on feature
$j$ down to some point of a path. One depth-first pass per row keeps two values
at each interior quadrature node $t_k$.

- $P(t_k)$, the product of the factors on the way down, times the node's weight
- $S(t_k)$, the sum of $v P(t_k)$ over the leaves below, on the way back up

For a split on feature $j$ with children $c$, the interior nodes contribute
the following sum. Terms on paths with $o_j=z_j=0$ contribute zero and can
be skipped.

$$
\Delta\phi_j = \sum_k \sum_c S_c(t_k)
  \left[\frac{o_j-z_j}{f_j(t_k)}\bigg|_{c} -
        \frac{o_j-z_j}{f_j(t_k)}\bigg|_{\text{before the split}}\right].
$$

The differences telescope along each path, including when a feature occurs
several times. The bracket depends on the model and whether the row goes left,
goes right or already missed an earlier split on the same feature. The compiler
can precompute coefficients for those states and combine small subtrees into
one instruction.

Both programs process independent tree pieces in parallel. They arrange used
features by column in blocks of 32 rows so neighboring lanes read adjacent
keys. A final pass transposes the sums back and writes zeros and bias terms.
For small batches the CPU can prepare keys and finish outputs while the GPU
still evaluates the trees.

- **Fused** uses 32-bit integer keys that preserve float ordering. Each piece
  uses the smallest Gauss–Legendre order from 1, 2, 3, 4, 6, 8, 12 or 16
  that covers its longest path. Each lane processes one or two rows.
- **Compact** sorts each feature's distinct split thresholds at compile time.
  Each input becomes a 16-bit bin index counting the thresholds at or below
  the value, plus one. Zero denotes a missing value. Every comparison with a
  model threshold is preserved, including equality. This extra lookup saves
  space and lets low-order kernels process up to four rows per lane.

### Gauss–Radau and the endpoint table

The compact compiler can use left Gauss–Radau quadrature. With $q$ interior
nodes and the fixed endpoint $t=0$, it is exact through degree $2q$. A path
with three distinct features therefore needs just one interior node and the
endpoint. At zero, the weighted contribution to feature $i$ reduces to

$$
w_0 v(o_i-z_i)\prod_{j\ne i}z_j.
$$

Only $o_i$ depends on the row. The compiler sums these terms into a
piecewise-constant `t0` table per output group and feature, with a separate
value for missing inputs. The preparation pass initializes the sums from
this table, leaving only the interior nodes for the tree walk. The compiler keeps
Gauss–Legendre when the extra lookups would be costly relative to the work
saved.

### Direct integration

The other accumulation modes, and atomic mode without a tree program, integrate
each path separately. One lane handles each feature. At each node $t$ the lanes compute the full
product once and share it. The lane for $i$ multiplies by the ratio of
$o_i-z_i$ to its own factor. For a missed split this ratio simplifies to
$-1/(1-t)$, which avoids division by a zero cover. When both $z_i$ and $o_i$
are zero, all contributions from that path vanish. Short paths use shuffles.
For larger orders, the shader restricts each `simd_product` to a single path
even when several paths share a SIMD-group.

| Distinct features after merging | 0 | 1–2 | 3–4 | 5–8 | 9–16 | 17–31 |
|---|---:|---:|---:|---:|---:|---:|
| Direct integration points | 0 | 1 | 2 | 4 | 8 | 16 |

`quadrature_points` reports the maximum from this table across the model,
even when a tree program uses a different rule. It is zero for the original
TreeSHAP algorithm or a bias-only model.

## Accumulation for both algorithms

- **atomic** (default) uses `atomic_float` to add contributions to the same
  output cell. Scheduling can change the addition order and the last few bits.
- **deterministic** gives each path element its own scratch slot. A two-stage
  Kahan reduction combines fixed 256-slot chunks in a fixed order per cell.
  The result is bit-identical across runs, threadgroup sizes and row-tile sizes.
  Scratch is tiled under a configurable budget.
- **simdgroup** combines matching output keys within the SIMD-group before
  one atomic add per key.

The host computes the bias in FP64. The deterministic reducer runs with
fast math disabled to preserve Kahan compensation.

## The host (metal-cpp)

`src/metal_host.hpp` reuses model buffers and scratch across calls. The
deterministic plan and its buffers are built on first deterministic use.
The host loads a supplied `.metallib` or compiles `shaders/treeshap.metal`
at runtime. It creates specialized tree pipelines on first use.

The host can wrap page-aligned input allocations of page-multiple length with
`bytesNoCopy`. The Python binding returns NumPy arrays backed by shared Metal
buffers. A buffer becomes available for reuse only after the last array or
view referencing it is gone. Each explainer caches up to two idle buffers
with a combined limit of 320 MiB. `trim_buffers()` releases idle buffers and scratch.
Live results remain valid after trimming or deleting the explainer.

## How correctness is maintained

CI checks the implementation at four levels.

1. **Golden tests** (`tests/test_vs_xgboost.py`): train real models across the
   objective allowlist and compare elementwise against
   `xgboost.predict(pred_contribs=True)` — plus local-accuracy (row sums equal the
   margin) and fp32-path gates.
2. **Property tests** (`tests/test_property_additivity.cpp`): randomized forests
   checked against an independent exact-Shapley oracle, including depth-31 bins,
   repeated features, tiny covers, and NaNs.
3. **Differential fixtures** (`tests/test_fixture.py`): frozen models replayed
   through both the CPU reference and every Metal mode; deterministic mode is pinned
   bit-stable across 100 reruns.
4. **Quadrature checks** (`tests/test_quadrature.py`) compare against exhaustive
   coalition enumeration, test every order boundary with a known analytic result,
   and check that paths packed together have independent products. They also
   exercise both tree programs, automatic switching, partial tiles and the
   lifetime of returned NumPy views.
   `tests/test_tree_program.cpp` interprets compiled tree programs on the CPU and
   `tests/test_metal_host.cpp` runs them on the GPU. Both compare random forests
   with the CPU reference, including missing and infinite values, zero covers,
   incomplete trees and row counts around every block and tile size.

The CPU reference (`reference/reference_shap.h`) implements the original path
weight recurrence. It serves as a separate check on the quadrature formula.
