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

### Fused tree program in atomic mode

A tree with $L$ leaves has about $L$ times its depth path elements, but only
$L-1$ splits. The default atomic mode therefore puts the shared prefixes of the
paths back together and walks whole trees. During model compilation the host
turns the paths into a stream of instructions and lookup tables. The format and
the compiler are in [`tree_program.h`](../include/metal_treeshap/tree_program.h).

Let $f_j(t)=(1-t)z_j+t o_j$, where $z_j$ and $o_j$ cover the splits on feature
$j$ down to some point of a path. One depth-first pass per row keeps two values
at each quadrature node $t_k$:

- $P(t_k)$, the product of the factors on the way down, times the node's weight
- $S(t_k)$, the sum of $v P(t_k)$ over the leaves below, on the way back up

A split on feature $j$ with children $c$ then needs a single output update.

$$
\Delta\phi_j = \sum_k \sum_c S_c(t_k)
  \left[\frac{o_j-z_j}{f_j(t_k)}\bigg|_{c} -
        \frac{o_j-z_j}{f_j(t_k)}\bigg|_{\text{before the split}}\right].
$$

The differences telescope along each path to equation 7, also for features that
occur several times. The bracket depends only on the model and on one of three
states: the row goes left, it goes right, or an earlier split on the same
feature already sent it elsewhere. The host tabulates every state in FP64, so
the kernel has no divisions and never sees a zero cover.

The kernel combines this with several fusions and layout changes.

- **Rows as lanes.** Each lane owns one row, or two for up to four nodes. All
  lanes follow the same instructions, so there are no shuffles or divergent
  branches, and 32 or 64 rows share each instruction fetch.
- **Fused subtrees.** A subtree of at most three splits is one table lookup. The
  joint state of its splits selects the sums over all its leaves and the
  contributions of all its splits.
- **Transposed buffers.** One pass stores the used features by column in blocks
  of 32 rows and clears the sums. A last pass transposes the sums back and
  writes the zeros and the bias. Feature loads and atomic updates are contiguous
  across the lanes. For small batches the CPU does both passes.
- **Integer keys.** Features become integers with the same order as the floats.
  One subtraction and two unsigned comparisons give the state, and infinities
  and missing values need no extra work in the common case.
- **Order per piece.** Trees are cut into pieces of about 96 splits, which run
  in parallel and repeat only their common prefix. Each piece uses the smallest
  of 1, 2, 3, 4, 6, 8, 12 or 16 nodes that is exact for its longest path. This can
  be fewer than `quadrature_points`, which describes the direct kernel.
- **Row tiles.** Large batches run in tiles whose keys and sums take at most
  about 24 MiB.

The host falls back to direct integration if the paths share no prefixes, if a
path has more than 32 splits above its last fused subtree before merging repeated
features, or if the tables would not fit in FP32 or in a Metal buffer. Models
compiled for the other accumulation modes skip this step.

### Direct integration

The other accumulation modes, and atomic mode without a tree program, integrate
each path separately. One lane handles each feature. At each node $t$ the lanes compute the full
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

- **atomic** (default): a plain `atomic_float` add per split in the fused tree
  program, or per non-root element in the other kernels. Fastest; float addition order varies with scheduling, so reruns differ at ~1e-6.
- **deterministic**: every element owns a canonical scratch slot; a two-stage Kahan
  reduction (fixed 256-slot chunks, then a fixed-order combine per output cell) sums
  them with a shape that depends only on the model — **bit-identical output** across
  runs, threadgroup sizes, and row-tile sizes, plus better accuracy than plain fp32
  addition. Scratch is tiled under a configurable budget. It cannot use the fused
  tree program and took 35 to 45 times as long as atomic quadrature on larger models.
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
  memory directly. The GPU normally fills the zeros and bias. For small atomic
  quadrature batches the CPU reads the input and writes the output itself, which
  avoids separate GPU dispatches and barriers.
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
   `tests/test_tree_program.cpp` interprets compiled tree programs on the CPU and
   `tests/test_metal_host.cpp` runs them on the GPU. Both compare random forests
   with the CPU reference, including missing and infinite values, zero covers,
   incomplete trees and row counts around every block and tile size.

The CPU reference (`reference/reference_shap.h`) implements the original path
weight recurrence. It serves as a separate check on the quadrature formula.
