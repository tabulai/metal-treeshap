# How metal-treeshap works

Both Metal kernels compute first-order, path-dependent
[TreeSHAP](https://arxiv.org/abs/1802.03888) contributions.
They share the packed paths from [GPUTreeShap](https://arxiv.org/abs/2010.13972),
split evaluation and output reduction. By default, `algorithm="quadrature"`
integrates each path with adaptive Gauss–Legendre quadrature. Select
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

`include/metal_treeshap/preprocess.h` mirrors GPUTreeShap's device preprocessing with
plain C++20 (on unified memory there is no transfer to hide, so the CPU does this
once per model):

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

The `quadrature` kernel evaluates the leaf polynomial in equations 7–10 of
[Wettenstein, Mitchell and Yu](https://arxiv.org/abs/2605.04497). It operates on
the same packed paths as the original kernel. For a leaf value $v$, let $z_j$
be the product of cover fractions for feature $j$ and let $o_j$ be 1 if the
row satisfies every split on that feature, or 0 otherwise. The contribution
of this path to feature $i$ is

$$
\phi_i = v(o_i-z_i)\int_0^1 \prod_{j\ne i} ((1-t)z_j + t o_j)\,dt.
$$

With $d$ distinct features the integrand has degree at most $d-1$. A $q$-point
Gauss–Legendre rule integrates polynomials through degree $2q-1$. Each path uses
the smallest available order with $2q \ge d$. Choosing the order by degree
avoids estimating an error tolerance.

| Distinct features after merging | 0 | 1–2 | 3–4 | 5–8 | 9–16 | 17–31 |
|---|---:|---:|---:|---:|---:|---:|
| Integration points | 0 | 1 | 2 | 4 | 8 | 16 |

### Cached integrals in the atomic kernel

A fixed path has only two outcomes per feature. Let $S$ be the set of
features whose splits pass. During model compilation the host evaluates
one table per eligible path, using the same quadrature order as above.

$$
B(M) = \sum_k \frac{w_k}{1-t_k}
       \prod_j \left((1-t_k)z_j + t_k \, \mathbf{1}_{j\in M}\right).
$$

For feature $i$, choose $M=S\setminus\{i\}$. Its factor is $(1-t_k)z_i$,
so the denominator cancels and the remaining polynomial still has degree
at most $d-1$. This gives

$$
\phi_i = v B(M) \times
\begin{cases}
(1-z_i)/z_i & i\in S,\\
-1 & i\notin S.
\end{cases}
$$

The GPU evaluates the splits and uses a single SIMD ballot to capture
the hit mask for all cached paths in a bin. Each feature lane extracts
its path mask, clears its own bit, loads one value and accumulates its
contribution in the same kernel. Clearing a bit makes the full-set entry
unreachable. All $d$ features share $2^d-1$ FP32 values.

[The host](../include/metal_treeshap/quadrature.h) computes the table
entries in FP64 from the packed covers. Parallel workers write directly
into the segment buffer after the original bin boundaries. A root has
no split, so its unused missing-branch field holds the table offset.
Values 0 and 1 still select direct integration. This keeps the 32-byte
element layout and the original kernel bindings.

The cache is bounded to 128 MiB per compiled model and at most 13 distinct
features per path. Private storage also needs a temporary upload buffer.
The host skips paths with cover products at or below $10^{-26}$, unsafe
leaf scaling or insufficient space. Models compiled for the other reducers
skip table construction entirely. Banks of at most four rows integrate
directly because there is little reuse across rows.

### Direct integration

One lane handles each feature. At each node $t$ the lanes compute the full
product once and share it. The lane for $i$ multiplies by the ratio of
$o_i-z_i$ to its own factor. For a missed split this ratio simplifies to
$-1/(1-t)$, which avoids division by a zero cover. When both $z_i$ and $o_i$
are zero, all contributions from that path vanish. Short paths use shuffles.
For larger orders, the shader restricts each `simd_product` to a single path
even when several paths share a SIMD-group.

The degree guarantee holds in real arithmetic. FP32 products and accumulation
still round. The host computes the bias separately and reports the maximum
rule size as `quadrature_points` (zero for the original kernel or a bias-only
model). The current 32-lane layout supports up to 31 distinct features per path.

## Accumulation for both algorithms

Each element's contribution `phi` then has to reach the output row. That's where the
three **accumulation modes** differ:

- **atomic** (default): a plain `atomic_float` add per non-root element. Fastest;
  float addition order varies with scheduling, so reruns differ at ~1e-6.
- **deterministic**: every element owns a canonical scratch slot; a two-stage Kahan
  reduction (fixed 256-slot chunks, then a fixed-order combine per output cell) sums
  them with a shape that depends only on the model — **bit-identical output** across
  runs, threadgroup sizes, and row-tile sizes, plus better accuracy than plain fp32
  addition. Scratch is tiled under a configurable budget. Costs ~1.8× atomic.
- **simdgroup**: pre-aggregates matching output keys within the SIMD-group before one
  atomic per key. Kept as an experiment for other GPU/model shapes.

Apple GPUs have no fp64, so accuracy comes from structure instead: fp64 bias
computation on the host, Kahan compensation in the deterministic reducer (compiled
with fast math disabled), and continuous differential testing.

## The host (metal-cpp)

`src/metal_host.hpp` compiles a model once into persistent GPU buffers and reuses
them across calls. Design points worth knowing:

- **Zero-copy I/O**: page-aligned inputs and outputs are wrapped with `bytesNoCopy`;
  the Python layer allocates the result page-aligned so the GPU writes NumPy-owned
  memory directly. The GPU normally fills the zeros and bias. For atomic
  quadrature outputs of at most 16 KiB, a host fill avoids a separate GPU
  dispatch and barrier.
- **Lazy deterministic metadata**: the deterministic plan and its buffers build on
  first deterministic use, so the default atomic path never pays for them.
- **No-throw encoding window**: all validation and allocation happens before a
  command encoder opens (a throw with an open encoder is a process abort in Metal),
  with an RAII guard as defense in depth.
- Kernels compile **at runtime** from `shaders/treeshap.metal` when no offline
  metallib is present — no Xcode Metal toolchain required.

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
   and check that paths packed together have independent products.

The CPU reference (`reference/reference_shap.h`) implements the original path
weight recurrence. It serves as a separate check on the quadrature formula.
