// SPDX-License-Identifier: Apache-2.0
// Part of metal-treeshap (see LICENSE and NOTICE); ported from RAPIDS GPUTreeShap.
//
// metal-treeshap: first-order TreeSHAP and Quadrature-TreeSHAP for Apple GPUs.
//
// Port of gpu_treeshap.h's ShapKernel (CUDA) to Metal Shading Language. See
// docs/how-it-works.md for the pipeline and the CUDA->Metal mapping decisions, and
// Mitchell, Frank & Holmes (arXiv:2010.13972) for the algorithm.
//
// STATUS: locally validated on an M4 Max through the checked-in metal-cpp host and CTests.
// All seven frozen fixtures pass across atomic, SIMD-group and deterministic accumulation,
// shared/private model storage, 32/64/128/256-thread threadgroups, and broad row-bank sweeps;
// worst observed Metal error is 6.505e-6. Execution width is 32.
// Requires Apple Silicon (Apple7+/M1+, Metal 3 for atomic_float).
//
// Design notes (vs the CUDA original):
//  * warp -> simdgroup: both 32-wide on Apple GPUs; max path length 32 unchanged.
//  * active_labeled_partition/__match_any_sync -> sorted-contiguity boundary trick:
//    elements are pre-sorted by (bin, path, feature), so path groups are contiguous lanes;
//    boundaries come from one ballot + clz/ctz bit math.
//  * __shfl_up_sync -> clamped-index simd_shuffle (MSL simd_shuffle_up is undefined for
//    low lanes, whereas CUDA returns the lane's own value; the algorithm multiplies that
//    term by rank==0 so any *finite* value works, but NaN/Inf garbage would poison it —
//    hence the clamp).
//  * atomicAdd(double) -> atomic_float fetch_add (fp32), either directly per path element
//    or after SIMD-group aggregation by output key. Deterministic mode writes canonical
//    per-element partials and reduces them in fixed path-id order. Bias is prefilled.
//  * PathElement is a 32-byte explicit layout shared with include/metal_treeshap/paths.h
//    (GpuPathElement); zero_fraction is fp32 here (host keeps fp64 until packing).
//  * Dataset is dense row-major fp32; NaN encodes missing.

#include <metal_stdlib>
using namespace metal;

struct PathElement {          // must match GpuPathElement in paths.h (32 bytes)
  uint  path_idx;
  int   feature_idx;          // -1 == root
  int   group;
  float zero_fraction;
  float v;
  float lower;
  float upper;
  uint  is_missing_branch;
};

struct Params {
  uint num_rows;              // rows in the current tile
  uint row_offset;            // first row of the tile in X and phis
  uint num_cols;
  uint num_groups;
  uint num_bins;              // == bins_per_row in the CUDA code
  uint rows_per_simdgroup;    // CUDA kRowsPerWarp analogue, selected by the host
};

struct OutputFillParams {     // must match OutputFillParams in metal_host.hpp
  uint num_rows;
  uint num_groups;
  uint num_cols;
};

struct DeterministicParams {
  uint num_rows;              // rows in the current tile
  uint row_offset;            // first row of the tile in X and phis
  uint num_cols;
  uint num_groups;
  uint num_bins;
  uint rows_per_simdgroup;
  uint num_partials;
  uint num_active_cells;
  uint num_chunks;            // stage-A work items per row
};

struct ReductionCell {        // matches DeterministicReductionCell in deterministic.h
  uint group;
  uint feature;
  uint begin;
  uint end;
};

struct ReductionChunk {       // matches DeterministicReductionChunk in deterministic.h
  uint begin;                 // partial-slot range [begin, end), one cell, <= 256 slots
  uint end;
};

constant constexpr uint kSimdWidth = 32;

inline bool EvaluateSplit(thread const PathElement& e, float x) {
  // NaN routes to the missing branch. Integer bit test rather than isnan(): this library
  // compiles with fast math, whose no-NaN assumption is demonstrably active (x != x folds
  // to false under the default compile options), and isnan() survives only through builtin
  // special-casing that a future OS Metal compiler need not preserve.
  if ((as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u) return e.is_missing_branch != 0;
  if (x >= e.lower && x < e.upper) return true;
  // +inf satisfies no half-open interval (inf < inf is false); route it like any value
  // above every finite threshold: follow iff the interval extends to +infinity. Must match
  // XgboostSplitCondition::EvaluateSplit in paths.h. Integer bit compare so the fast-math
  // main library cannot fold the infinity test.
  return as_type<uint>(x) == 0x7F800000u && as_type<uint>(e.upper) == 0x7F800000u;
}

// Contiguous sub-simdgroup [start, start+size): all shuffles rebased to `start`.
struct ContiguousGroup {
  uint start;
  uint size;
  uint rank;  // this lane's rank within the group

  template <typename T>
  T Shfl(T val, uint src_rank) const { return simd_shuffle(val, start + src_rank); }

  // CUDA __shfl_up_sync(…, 1) semantics for our use: lanes with rank==0 read themselves
  // (the value is multiplied by rank==0 downstream, so it only needs to be finite).
  float ShflUp1(float val, uint lane) const {
    return simd_shuffle(val, (rank == 0) ? lane : (lane - 1));
  }
};

template <bool kSimdgroupAggregation>
struct OutputAccumulator;

template <>
struct OutputAccumulator<false> {
  static inline void Add(device atomic_float* phis, constant Params& p, ulong row,
                         thread const PathElement& e, bool is_root, float phi, uint lane) {
    (void)lane;
    if (is_root) return;
    const ulong out = (row * p.num_groups + ulong(e.group)) * (p.num_cols + 1) +
                      ulong(e.feature_idx);
    atomic_fetch_add_explicit(&phis[out], phi, memory_order_relaxed);
  }
};

template <>
struct OutputAccumulator<true> {
  static inline void Add(device atomic_float* phis, constant Params& p, ulong row,
                         thread const PathElement& e, bool is_root, float phi, uint lane) {
    // Coalesce all contributions in this SIMD-group that target the same output key.
    ulong remaining = ulong(simd_ballot(!is_root));
    while (remaining != 0) {
      const uint leader = ctz(remaining);
      const int key_group = simd_shuffle(e.group, leader);
      const int key_feature = simd_shuffle(e.feature_idx, leader);
      const bool matches = !is_root && e.group == key_group && e.feature_idx == key_feature;
      const ulong match_mask = ulong(simd_ballot(matches));
      const float aggregate = simd_sum(matches ? phi : 0.0f);
      if (lane == leader) {
        const ulong out = (row * p.num_groups + ulong(key_group)) * (p.num_cols + 1) +
                          ulong(key_feature);
        atomic_fetch_add_explicit(&phis[out], aggregate, memory_order_relaxed);
      }
      remaining &= ~match_mask;
    }
  }
};

inline float TreeShapContribution(thread const ContiguousGroup& g, float zero_fraction,
                                  float one_fraction, uint lane) {
  const uint D = g.size - 1;
  // ---- GroupPath::Extend, d = 1 .. g.size-1 (cooperative across the group) ----
  float pweight = (g.rank == 0) ? 1.0f : 0.0f;
  for (uint d = 1; d < g.size; d++) {
    const float2 zo = g.Shfl(float2(zero_fraction, one_fraction), d);
    const float left_pweight = g.ShflUp1(pweight, lane);
    const float inv = 1.0f / float(d + 1);
    // pweight = pweight * z_d * max(d - rank, 0)/(d+1) + o_d * left * rank/(d+1)
    pweight = pweight * zo.x * float(max(int(d) - int(g.rank), 0)) * inv;
    pweight = fma(zo.y * left_pweight, float(g.rank) * inv, pweight);
  }

  // ---- UnwoundPathSum: every lane unwinds its own feature simultaneously ----
  float next_one_portion = g.Shfl(pweight, D);
  float total = 0.0f;
  const float zero_frac_div_depth = zero_fraction / float(D + 1);
  for (int j = int(D) - 1; j >= 0; j--) {
    const float ith_pweight = g.Shfl(pweight, uint(j));
    const float precomputed = float(int(D) - j) * zero_frac_div_depth;
    const float tmp = next_one_portion * float(D + 1) / float(j + 1);
    total = fma(tmp, one_fraction, total);
    next_one_portion = fma(-tmp, precomputed, ith_pweight);
    const float numerator = (1.0f - one_fraction) * ith_pweight;
    if (precomputed > 0.0f) total += numerator / precomputed;
  }
  return total * (one_fraction - zero_fraction);
}

// Quadrature-TreeSHAP (Wettenstein, Mitchell & Yu, arXiv:2605.04497, Eqs. 7-10).
// P(t) = product_j [(1-t) z_j + t o_j] after merging repeated splits.
// For feature i integrate (o_i - z_i) times the product excluding i. The degree
// is at most D-1 for D distinct features. A Q-point rule covers degree 2Q-1.
// (node, weight) on [0,1] from numpy.polynomial.legendre.leggauss(Q), shifted
// and scaled by 1/2. The rule of order Q starts at index Q-1.
constant float2 kGaussLegendre[] = {
    float2(0.500000000000f, 1.000000000000f),
    float2(0.211324865405f, 0.500000000000f),
    float2(0.788675134595f, 0.500000000000f),
    float2(0.069431844203f, 0.173927422569f),
    float2(0.330009478208f, 0.326072577431f),
    float2(0.669990521792f, 0.326072577431f),
    float2(0.930568155797f, 0.173927422569f),
    float2(0.019855071751f, 0.050614268145f),
    float2(0.101666761293f, 0.111190517227f),
    float2(0.237233795042f, 0.156853322939f),
    float2(0.408282678752f, 0.181341891689f),
    float2(0.591717321248f, 0.181341891689f),
    float2(0.762766204958f, 0.156853322939f),
    float2(0.898333238707f, 0.111190517227f),
    float2(0.980144928249f, 0.050614268145f),
    float2(0.005299532504f, 0.013576229706f),
    float2(0.027712488463f, 0.031126761969f),
    float2(0.067184398806f, 0.047579255841f),
    float2(0.122297795822f, 0.062314485628f),
    float2(0.191061877799f, 0.074797994408f),
    float2(0.270991611171f, 0.084578259698f),
    float2(0.359198224610f, 0.091301707522f),
    float2(0.452493745081f, 0.094725305228f),
    float2(0.547506254919f, 0.094725305228f),
    float2(0.640801775390f, 0.091301707522f),
    float2(0.729008388829f, 0.084578259698f),
    float2(0.808938122201f, 0.074797994408f),
    float2(0.877702204178f, 0.062314485628f),
    float2(0.932815601194f, 0.047579255841f),
    float2(0.972287511537f, 0.031126761969f),
    float2(0.994700467496f, 0.013576229706f),
};

template <uint Q>
inline float IntegratePath(thread const ContiguousGroup& g, float z, float o) {
  float sum = 0.0f;
  #pragma unroll
  for (uint k = 0; k < Q; ++k) {
    const float2 rule = kGaussLegendre[Q - 1 + k];
    const float t = rule.x;
    const float off = (1.0f - t) * z;
    const float on = off + t;
    float product = o ? on : off;

    if (Q == 2) {
      // Three or four features. Two steps of a suffix product give rank 1
      // the entire product. The root at rank 0 supplies the neutral factor.
      #pragma unroll
      for (uint stride = 1; stride <= 2; stride *= 2) {
        const uint src = g.rank + stride;
        product *= g.Shfl(product, g.rank != 0 && src < g.size ? src : 0u);
      }
      product = g.Shfl(product, 1);
    } else {
      // Among paths using this rule, two starts are separated by at least
      // Q+2 lanes (Q+1 distinct features plus the root). Each interval of
      // that width identifies at most one path. Reduce only its active lanes,
      // even in bins with mixed orders or a partially occupied SIMD-group.
      constexpr uint width = Q + 2;
      #pragma unroll
      for (uint first = 0; first + width <= kSimdWidth; first += width) {
        if (g.start >= first && g.start < first + width) {
          product = simd_product(product);
        }
      }
    }

    // Fold the excluded factor into the slope. On a miss, -z / ((1-t) z)
    // simplifies to -1 / (1-t), so no reciprocal ever sees a zero cover.
    // For z=o=0 the whole path contributes zero, including this feature.
    const float slope = o ? (1.0f - z) / on : -1.0f / (1.0f - t);
    sum = fma(product, rule.y * slope, sum);
  }
  return sum;
}

inline float QuadratureContribution(thread const ContiguousGroup& g, float z, float o) {
  const uint d = g.size - 1;
  if (d == 0) return 0.0f;
  if (d <= 2) {
    // One midpoint. The root's neutral factor supplies the empty product.
    const uint other = d == 1 ? 0u : (g.rank == 1 ? 2u : 1u);
    return (o - z) * g.Shfl(0.5f * (o + z), other);
  }
  if (d <= 4) return IntegratePath<2>(g, z, o);
  if (d <= 8) return IntegratePath<4>(g, z, o);
  if (d <= 16) return IntegratePath<8>(g, z, o);
  return IntegratePath<16>(g, z, o);
}

template <bool Aggregate>
inline void StoreContribution(device atomic_float* phis, device const uint*, constant Params& p,
                              ulong row, uint, thread const PathElement& e, float phi, uint lane) {
  OutputAccumulator<Aggregate>::Add(phis, p, row + p.row_offset, e, e.feature_idx < 0,
                                    phi, lane);
}

template <bool Aggregate>
inline void StoreContribution(device float* partials, device const uint* slots,
                              constant DeterministicParams& p, ulong row, uint idx,
                              thread const PathElement& e, float phi, uint) {
  if (e.feature_idx >= 0) partials[row * p.num_partials + slots[idx]] = phi;
}

// Both algorithms use the same path layout, row tiling, split logic and reducers.
// Template arguments keep the two inner loops in separate Metal pipelines.
template <bool Quadrature, bool Aggregate, typename Output, typename Parameters>
inline void ShapFirstOrderImpl(device const float* X, device const PathElement* elements,
                               device const uint* bin_segments, device Output* out,
                               device const uint* slots, constant Parameters& p, uint tid,
                               uint lane) {
  // ---- Work assignment (CUDA ConfigureThread) ----
  // 64-bit work-count arithmetic so this can never disagree with the host's 64-bit
  // dispatch math on extreme shapes (the host additionally rejects dispatches whose
  // thread count would exceed 32-bit grid coordinates).
  const uint simd_id = tid / kSimdWidth;  // grid is dispatched as a multiple of 32
  const ulong banks =
      (ulong(p.num_rows) + p.rows_per_simdgroup - 1) / p.rows_per_simdgroup;
  if (ulong(simd_id) >= ulong(p.num_bins) * banks) return;

  const uint bin_idx = uint(ulong(simd_id) % p.num_bins);
  const ulong bank = ulong(simd_id) / p.num_bins;
  const uint seg_start = bin_segments[bin_idx];
  const uint seg_end = bin_segments[bin_idx + 1];
  const uint n_active = seg_end - seg_start;

  // Inactive lanes exit; every simd_shuffle below reads only from lanes that remain active
  // (sources are always members of the reader's own group), which MSL permits.
  if (lane >= n_active) return;

  const PathElement e = elements[seg_start + lane];
  const bool is_root = e.feature_idx < 0;
  const float zero_fraction = e.zero_fraction;

  // ---- Contiguous labeled partition by path_idx (replaces __match_any_sync) ----
  const uint prev_path = simd_shuffle(e.path_idx, (lane == 0) ? 0u : (lane - 1));
  const bool boundary = (lane == 0) || (e.path_idx != prev_path);
  const uint bmask = uint(uint64_t(simd_ballot(boundary)));
  const uint below_inc = bmask & ((lane == 31) ? 0xFFFFFFFFu : ((1u << (lane + 1)) - 1u));
  const uint above = bmask & ~((lane == 31) ? 0xFFFFFFFFu : ((1u << (lane + 1)) - 1u));

  ContiguousGroup g;
  g.start = 31 - clz(below_inc);                    // highest boundary at or below this lane
  const uint g_end = (above != 0) ? ctz(above) : n_active;
  g.size = g_end - g.start;
  g.rank = lane - g.start;

  const ulong row_begin = ulong(bank) * p.rows_per_simdgroup;
  const ulong row_end = min(row_begin + p.rows_per_simdgroup, ulong(p.num_rows));

  for (ulong row = row_begin; row < row_end; row++) {
    const ulong output_row = row + p.row_offset;
    // one_fraction: does this row satisfy my element's split? (root: always 1)
    const float one_fraction =
        is_root ? 1.0f
                : (EvaluateSplit(e, X[output_row * p.num_cols + uint(e.feature_idx)])
                       ? 1.0f
                       : 0.0f);

    const float value = Quadrature
        ? QuadratureContribution(g, zero_fraction, one_fraction)
        : TreeShapContribution(g, zero_fraction, one_fraction, lane);
    StoreContribution<Aggregate>(out, slots, p, row, seg_start + lane, e, value * e.v, lane);
  }
}

// Output prefill: zeros in the feature columns, per-group bias in the trailing column.
// Replaces two full CPU passes over the output (memset+bias before dispatch, and — when
// the host can wrap the caller's buffer — the copy-back after), neither of which
// overlapped GPU work. The host falls back to the CPU fill for outputs whose element
// count exceeds this kernel's 32-bit grid coordinate.
[[max_total_threads_per_threadgroup(256)]]
kernel void fill_output_bias(
    device float* phis            [[buffer(0)]],
    device const float* bias      [[buffer(1)]],
    constant OutputFillParams& p  [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = ulong(p.num_rows) * p.num_groups * (p.num_cols + 1);
  if (ulong(tid) >= total) return;
  const uint stride = p.num_cols + 1;
  const uint col = tid % stride;
  phis[tid] = (col == p.num_cols) ? bias[(tid / stride) % p.num_groups] : 0.0f;
}

// Separate entrypoints keep the baseline pipeline free of the SIMD aggregation loop and
// its register footprint. This is deliberately not a runtime Params branch.
[[max_total_threads_per_threadgroup(256)]]
kernel void shap_first_order(
    device const float* X               [[buffer(0)]],
    device const PathElement* elements  [[buffer(1)]],
    device const uint* bin_segments     [[buffer(2)]],
    device atomic_float* phis           [[buffer(3)]],
    constant Params& p                  [[buffer(4)]],
    uint tid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ShapFirstOrderImpl<false, false>(X, elements, bin_segments, phis, nullptr, p, tid, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void shap_first_order_simdgroup(
    device const float* X               [[buffer(0)]],
    device const PathElement* elements  [[buffer(1)]],
    device const uint* bin_segments     [[buffer(2)]],
    device atomic_float* phis           [[buffer(3)]],
    constant Params& p                  [[buffer(4)]],
    uint tid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ShapFirstOrderImpl<false, true>(X, elements, bin_segments, phis, nullptr, p, tid, lane);
}

// ---- Phase-2 deterministic accumulation ---------------------------------------
// Stage 1 computes the same per-path contributions, but every non-root
// element owns one canonical scratch slot. There are no atomics and every slot is fully
// written for every row in the tile. The two reduction stages below then sum each output
// cell's slots in fixed path-id order through model-defined 256-slot chunks. The host
// tiles rows so scratch stays within a configurable byte budget.
[[max_total_threads_per_threadgroup(256)]]
kernel void shap_partials(
    device const float* X                    [[buffer(0)]],
    device const PathElement* elements       [[buffer(1)]],
    device const uint* bin_segments          [[buffer(2)]],
    device const uint* partial_slot_by_elem  [[buffer(3)]],
    device float* partials                   [[buffer(4)]],
    constant DeterministicParams& p          [[buffer(5)]],
    uint tid                                 [[thread_position_in_grid]],
    uint lane                                [[thread_index_in_simdgroup]]) {
  ShapFirstOrderImpl<false, false>(X, elements, bin_segments, partials, partial_slot_by_elem,
                                   p, tid, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void quadrature_first_order(
    device const float* X               [[buffer(0)]],
    device const PathElement* elements  [[buffer(1)]],
    device const uint* bin_segments     [[buffer(2)]],
    device atomic_float* phis           [[buffer(3)]],
    constant Params& p                  [[buffer(4)]],
    uint tid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ShapFirstOrderImpl<true, false>(X, elements, bin_segments, phis, nullptr, p, tid, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void quadrature_first_order_simdgroup(
    device const float* X               [[buffer(0)]],
    device const PathElement* elements  [[buffer(1)]],
    device const uint* bin_segments     [[buffer(2)]],
    device atomic_float* phis           [[buffer(3)]],
    constant Params& p                  [[buffer(4)]],
    uint tid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  ShapFirstOrderImpl<true, true>(X, elements, bin_segments, phis, nullptr, p, tid, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void quadrature_partials(
    device const float* X                    [[buffer(0)]],
    device const PathElement* elements       [[buffer(1)]],
    device const uint* bin_segments          [[buffer(2)]],
    device const uint* partial_slot_by_elem  [[buffer(3)]],
    device float* partials                   [[buffer(4)]],
    constant DeterministicParams& p          [[buffer(5)]],
    uint tid                                 [[thread_position_in_grid]],
    uint lane                                [[thread_index_in_simdgroup]]) {
  ShapFirstOrderImpl<true, false>(X, elements, bin_segments, partials, partial_slot_by_elem,
                                   p, tid, lane);
}

// ---- Fused Quadrature-TreeSHAP ------------------------------------------------
// The default atomic path. Instead of integrating every path on its own, it walks whole
// trees once per row and updates the output once per split. The host compiles the model
// into a stream of instructions and tables, see include/metal_treeshap/tree_program.h for
// the format and the math. Three passes run for each tile of rows:
//
//   prepare_tree_rows   transpose the used features into integer keys, clear the sums
//   quadrature_trees    traverse the trees, 32 or 64 rows per SIMD-group
//   finish_tree_rows    transpose the sums back and add zeros and the bias
//
// Each lane owns R rows and all lanes of a SIMD-group follow the same instructions, so
// there are no shuffles and no divergent branches, and the stream is read only once for
// 32 * R rows. The transposed buffers store 32 consecutive rows of one column together,
// which makes every feature load and every atomic update contiguous across the lanes.
struct TreeParams {           // must match TreeKernelParams in metal_host.hpp
  uint num_rows;              // rows in the current tile
  uint row_offset;            // first row of the tile in X and phis
  uint num_cols;
  uint num_groups;
  uint num_features;          // columns of keys
  uint num_cells;             // columns of sums
  uint first_piece;
  uint num_blocks;            // blocks of 32 * R rows
  uint width;                 // rows stored together, 32 unless the tile is smaller
};

// Constants shared with tree_program.h.
constant constexpr uint kBlockSplits = 3;
constant constexpr uint kMaxStack = 32;
constant constexpr uint kFreshTree = 1u << 16;
constant constexpr uint kEndOfPiece = 1u << 17;
constant constexpr int kMissingKey = int(0x80000000);

[[max_total_threads_per_threadgroup(256)]]
kernel void prepare_tree_rows(
    device const float* X         [[buffer(0)]],
    device const uint* features   [[buffer(1)]],
    device int* keys              [[buffer(2)]],
    device float* sums            [[buffer(3)]],
    constant TreeParams& p        [[buffer(4)]],
    uint2 id [[thread_position_in_grid]]) {
  const uint row = id.x, lane = row % kSimdWidth;
  const ulong block = row / kSimdWidth;
  if (id.y >= p.num_features) {
    sums[(block * p.num_cells + (id.y - p.num_features)) * p.width + lane] = 0.0f;
    return;
  }
  int key = kMissingKey;  // also for the padding after the last row
  if (row < p.num_rows) {
    // Same order as the floats, see Key() in tree_program.h. NaN stays missing.
    const uint bits = as_type<uint>(X[ulong(row + p.row_offset) * p.num_cols + features[id.y]]);
    if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
      key = as_type<int>(bits >> 31 ? 0x80000000u - bits : bits);
    }
  }
  keys[(block * p.num_features + id.y) * p.width + lane] = key;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void finish_tree_rows(
    device const float* sums      [[buffer(0)]],
    device const int* cells       [[buffer(1)]],
    device const float* bias      [[buffer(2)]],
    device float* phis            [[buffer(3)]],
    constant TreeParams& p        [[buffer(4)]],
    uint2 id [[thread_position_in_grid]]) {
  const uint row = id.x, stride = p.num_cols + 1;
  const int cell = cells[id.y];
  float value = 0.0f;
  if (cell >= 0) {
    value = sums[(ulong(row / kSimdWidth) * p.num_cells + uint(cell)) * p.width +
                 row % kSimdWidth];
  } else if (id.y % stride == p.num_cols) {
    value = bias[id.y / stride];
  }
  phis[ulong(row + p.row_offset) * p.num_groups * stride + id.y] = value;
}

// 0 if the row goes left, 1 if it goes right, 2 if an earlier split on the feature
// already excluded it, times `stride`. The interval test wraps around below `lo`.
inline uint SplitState(int key, uint4 split, uint missing, uint stride) {
  const uint offset = as_type<uint>(key) - split.x;
  const uint state = offset < split.y ? 0u : (offset < split.z ? stride : 2u * stride);
  return key == kMissingKey ? missing : state;
}

// Q is the number of quadrature nodes and R the number of rows per lane. All state is in
// thread memory: threadgroup memory of this size would limit how many SIMD-groups a core
// can keep in flight.
template <uint Q, uint R>
[[max_total_threads_per_threadgroup(32)]]
kernel void quadrature_trees(
    device const int* keys        [[buffer(0)]],
    device const uint4* stream    [[buffer(1)]],
    device const float* tables    [[buffer(2)]],
    device const uint* pieces     [[buffer(3)]],
    device atomic_float* sums     [[buffer(4)]],
    constant TreeParams& p        [[buffer(5)]],
    constant float* weights       [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_threadgroup]]) {
  const uint block = group % p.num_blocks;
  if (block * kSimdWidth * R + lane >= p.num_rows) return;
  // Add r * num_features or r * num_cells to a column for the lane's r-th row.
  device const int* x = keys + ulong(block) * R * p.num_features * p.width + lane;
  device atomic_float* out = sums + ulong(block) * R * p.num_cells * p.width + lane;
  device const uint4* next = stream + pieces[p.first_piece + group / p.num_blocks];

  // P and S as defined in tree_program.h. A stack entry holds P for the second child of a
  // split until the first child is complete, and S of the first child after that. Entry 0
  // is unused, which spares the first block of a tree a special case.
  float stack[kMaxStack + 1][R][Q];
  float P[R][Q], S[R][Q] = {};
  ulong states[R] = {};  // two bits per open split
  uint depth = 0;

  for (;;) {
    const uint header = (next++)->x;

    // Finish the splits whose second child was the previous block.
    for (uint n = header & 0xFFu; n != 0; --n, --depth) {
      const uint2 split = (next++)->xy;  // table, cell
      #pragma unroll
      for (uint r = 0; r < R; ++r) {
        device const float* c = tables + split.x + uint(states[r] & 3) * (2 * Q);
        states[r] >>= 2;
        float phi = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float first = stack[depth][r][k];
          phi += S[r][k] * c[k] + first * c[Q + k];
          S[r][k] += first;
        }
        atomic_fetch_add_explicit(&out[(split.y + r * p.num_cells) * p.width], phi,
                                  memory_order_relaxed);
      }
    }
    if (header & kEndOfPiece) return;

    // Continue with the second child of the innermost open split, or with a new tree.
    const bool fresh = header & kFreshTree;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      #pragma unroll
      for (uint k = 0; k < Q; ++k) {
        const float second = stack[depth][r][k];
        stack[depth][r][k] = S[r][k];
        P[r][k] = fresh ? weights[k] : second;
      }
    }

    // Descend to the next block.
    for (uint n = (header >> 8) & 0xFFu; n != 0; --n) {
      const uint4 split = next[0], info = next[1];
      next += 2;
      ++depth;
      #pragma unroll
      for (uint r = 0; r < R; ++r) {
        const int key = x[(split.w + r * p.num_features) * p.width];
        const uint state = SplitState(key, split, info.x & 0xFFFFu, 1);
        states[r] = (states[r] << 2) | state;
        device const float* factor = tables + info.y + state * (2 * Q);
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          stack[depth][r][k] = P[r][k] * factor[Q + k];
          P[r][k] *= factor[k];
        }
      }
    }

    // Evaluate up to kBlockSplits splits and all their leaves with one lookup.
    uint row[R];
    uint cells[kBlockSplits];
    #pragma unroll
    for (uint r = 0; r < R; ++r) row[r] = next[1].y;
    #pragma unroll
    for (uint i = 0; i < kBlockSplits; ++i) {
      const uint4 split = next[2 * i], info = next[2 * i + 1];
      cells[i] = info.z;
      #pragma unroll
      for (uint r = 0; r < R; ++r) {
        const int key = x[(split.w + r * p.num_features) * p.width];
        row[r] += SplitState(key, split, info.x & 0xFFFFu, info.x >> 16);
      }
    }
    next += 2 * kBlockSplits;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      device const float* c = tables + row[r];
      #pragma unroll
      for (uint k = 0; k < Q; ++k) S[r][k] = P[r][k] * c[k];
      #pragma unroll
      for (uint i = 0; i < kBlockSplits; ++i) {
        float phi = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) phi += P[r][k] * c[(i + 1) * Q + k];
        atomic_fetch_add_explicit(&out[(cells[i] + r * p.num_cells) * p.width], phi,
                                  memory_order_relaxed);
      }
    }
  }
}

// Two rows per lane share the instruction decoding, but need twice the registers. That
// pays off only for low orders and when both rows exist.
#define QUADRATURE_TREES(Q, R)                                   \
  template [[host_name("quadrature_trees_q" #Q "x" #R)]] kernel  \
      decltype(quadrature_trees<Q, R>) quadrature_trees<Q, R>;
QUADRATURE_TREES(1, 1)
QUADRATURE_TREES(2, 1)
QUADRATURE_TREES(3, 1)
QUADRATURE_TREES(4, 1)
QUADRATURE_TREES(6, 1)
QUADRATURE_TREES(8, 1)
QUADRATURE_TREES(12, 1)
QUADRATURE_TREES(16, 1)
QUADRATURE_TREES(1, 2)
QUADRATURE_TREES(2, 2)
QUADRATURE_TREES(3, 2)
QUADRATURE_TREES(4, 2)

// Two-stage fixed-shape reduction. A fully serial per-cell chain (the Phase-2.1 design)
// left only rows*cells threads in flight with chains of tens of thousands of dependent
// adds on large models; splitting every cell's slot segment into fixed 256-slot chunks
// multiplies the stage-A parallelism by ~chunks/cells while keeping the summation shape
// a pure function of the model. Kahan compensation is safe in both stages because each
// scratch/output word has exactly one writer. The host builds both entrypoints from a
// separate library with fast math disabled; otherwise reassociation legally collapses
// the compensation back to ordinary summation.
//
// Stage A: one thread exclusively owns one (row, chunk) and Kahan-sums its slot run.
[[max_total_threads_per_threadgroup(256)]]
kernel void reduce_partials_chunks(
    device const float* partials          [[buffer(0)]],
    device const ReductionChunk* chunks   [[buffer(1)]],
    device float* chunk_sums              [[buffer(2)]],
    constant DeterministicParams& p       [[buffer(3)]],
    uint tid                              [[thread_position_in_grid]]) {
  const ulong work = ulong(p.num_rows) * p.num_chunks;
  if (ulong(tid) >= work) return;
  const uint row = tid / p.num_chunks;
  const uint chunk_idx = tid % p.num_chunks;
  const ReductionChunk chunk = chunks[chunk_idx];
  float sum = 0.0f;
  float compensation = 0.0f;
  const ulong partial_base = ulong(row) * p.num_partials;
  for (uint i = chunk.begin; i < chunk.end; ++i) {
    const float y = partials[partial_base + i] - compensation;
    const float next = sum + y;
    compensation = (next - sum) - y;
    sum = next;
  }
  chunk_sums[ulong(row) * p.num_chunks + chunk_idx] = sum;
}

// Stage B: one thread exclusively owns one active (row, group, feature) cell and
// Kahan-combines its chunk sums in fixed chunk order (cells' begin/end are CHUNK
// indices here). For a cell that fits one chunk this is bit-identical to the previous
// fully-serial reducer.
[[max_total_threads_per_threadgroup(256)]]
kernel void reduce_chunks_serial(
    device const float* chunk_sums        [[buffer(0)]],
    device const ReductionCell* cells     [[buffer(1)]],
    device float* phis                    [[buffer(2)]],
    constant DeterministicParams& p       [[buffer(3)]],
    uint tid                              [[thread_position_in_grid]]) {
  const ulong work = ulong(p.num_rows) * p.num_active_cells;
  if (ulong(tid) >= work) return;
  const uint row = tid / p.num_active_cells;
  const uint cell_idx = tid % p.num_active_cells;
  const ReductionCell cell = cells[cell_idx];
  float sum = 0.0f;
  float compensation = 0.0f;
  const ulong chunk_base = ulong(row) * p.num_chunks;
  for (uint i = cell.begin; i < cell.end; ++i) {
    const float y = chunk_sums[chunk_base + i] - compensation;
    const float next = sum + y;
    compensation = (next - sum) - y;
    sum = next;
  }

  const ulong output_row = ulong(row) + p.row_offset;
  const ulong out = (output_row * p.num_groups + cell.group) * (p.num_cols + 1) +
                    cell.feature;
  phis[out] = sum;
}

// ---- Fast Fused Quadrature-TreeSHAP (v2) --------------------------------------
// Uses 16-bit per-feature quantized cut bins (ushort2 keys), selective Left Gauss-Radau
// (t = 0 folded into sums during prepare), zero-table OpenH3 7-split blocks on open
// trees, and H3-PAIR 7-split blocks with zero-table open Enter/Pair-Root, 1*Q Open
// Finish, compile-time cell folding, and compact B1/B2/B3 table rows on Q >= 5.
constant constexpr uint kFastRootBlock     = 1u << 18;
constant constexpr uint kFastIsPairBlk     = 1u << 19;
constant constexpr uint kFastIsOpenPairBlk = 1u << 20;
constant constexpr uint kFastB3NcShift     = 21u;
constant constexpr uint kFastIsB3Blk       = 1u << 19;
constant constexpr uint kFastIsOpenH2Blk   = 1u << 20;
constant constexpr uint kFastNoCell        = 0xFFFFu;
constant constexpr uint kFastFoldC0        = 0xFFFEu;
constant constexpr uint kFastFoldSh        = 0xFFFDu;

constant uint kFastQ       [[function_constant(0)]];
constant uint kFastR       [[function_constant(1)]];
constant bool kFastHasT0   [[function_constant(2)]];
constant bool kFastUsePair [[function_constant(3)]];
constant bool kFastUseCB   [[function_constant(4)]];

struct FastTreeParams {  // must match FastTreeKernelParams in metal_host.hpp
  uint num_rows;
  uint row_offset;
  uint num_cols;
  uint num_groups;
  uint num_features;
  uint num_cells;
  uint first_piece;
  uint num_blocks;
  uint num_pieces;
  uint width;
  uint scratch_blocks;  // blocks in sums (1 if tile_rows <= 32, else even)
};

struct FastTreeQConst {  // must match fast_tree_program::QConst in tree_program.h
  float4 b3[16];
  float weights[16];
  float t[16];
  float s[16];
};

inline uint FastFloatToUKey(float x) {
  const uint bits = as_type<uint>(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  return (bits >> 31) ? (0u - bits) : (bits ^ 0x80000000u);
}

inline ushort FastQuantizeFeature(float val, device const int* cuts, uint n_cuts) {
  const uint bits = as_type<uint>(val);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0;
  const int key = as_type<int>((bits >> 31) ? (0x80000000u - bits) : bits);
  uint lo = 0u, hi = n_cuts;
  while (lo < hi) {
    const uint mid = (lo + hi) >> 1;
    if (cuts[mid] <= key) lo = mid + 1u;
    else hi = mid;
  }
  return ushort(lo + 1u);
}

inline float FastEvalT0(
    device const float* X, uint row, uint row_offset, uint num_cols, uint col,
    device const uint* cuts, uint nc, device const float* vals, uint vb, uint num_rows) {
  if (row >= num_rows) return 0.0f;
  const uint uk = FastFloatToUKey(X[ulong(row + row_offset) * num_cols + col]);
  if (uk == 0u) return vals[vb + nc + 1u];
  uint lo = 0u, hi = nc;
  while (lo < hi) {
    const uint m = (lo + hi) >> 1;
    if (cuts[m] <= uk) lo = m + 1u;
    else hi = m;
  }
  return vals[vb + lo];
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prepare_quad_v2(
    device const float* X          [[buffer(0)]],
    device const uint* features    [[buffer(1)]],
    device const uint2* feat_cuts  [[buffer(2)]],
    device const int* all_cuts     [[buffer(3)]],
    device ushort2* keys2          [[buffer(4)]],
    device float* sums             [[buffer(5)]],
    device const uint4* t0_meta    [[buffer(6)]],
    device const uint* t0_cuts     [[buffer(7)]],
    device const float* t0_vals    [[buffer(8)]],
    constant FastTreeParams& p     [[buffer(9)]],
    uint2 id [[thread_position_in_grid]]) {
  const uint lane = id.x % kSimdWidth;
  const ulong pb = id.x / kSimdWidth;
  const uint b0_idx = uint(pb * 2u);
  const uint b1_idx = b0_idx + 1u;
  const bool has_b1 = b1_idx < p.scratch_blocks;
  const uint row0 = b0_idx * kSimdWidth + lane;
  const uint row1 = b1_idx * kSimdWidth + lane;
  if (id.y >= p.num_features) {
    const uint cell = id.y - p.num_features;
    float v0 = 0.0f, v1 = 0.0f;
    if (kFastHasT0) {
      const uint4 meta = t0_meta[cell];
      if (meta.x != 0xFFFFFFFFu) {
        const uint col = features[meta.x];
        v0 = FastEvalT0(X, row0, p.row_offset, p.num_cols, col, t0_cuts + meta.y, meta.z,
                        t0_vals, meta.w, p.num_rows);
        if (has_b1) {
          v1 = FastEvalT0(X, row1, p.row_offset, p.num_cols, col, t0_cuts + meta.y, meta.z,
                          t0_vals, meta.w, p.num_rows);
        }
      }
    }
    const ulong off0 = (ulong(b0_idx) * p.num_cells + cell) * p.width + lane;
    sums[off0] = v0;
    if (has_b1) {
      sums[(ulong(b1_idx) * p.num_cells + cell) * p.width + lane] = v1;
    }
    return;
  }
  const uint lf = id.y, col = features[lf];
  const uint2 fc = feat_cuts[lf];
  device const int* cuts = all_cuts + fc.x;
  ushort q0 = 0, q1 = 0;
  if (row0 < p.num_rows) {
    q0 = FastQuantizeFeature(X[ulong(row0 + p.row_offset) * p.num_cols + col], cuts, fc.y);
  }
  if (has_b1 && row1 < p.num_rows) {
    q1 = FastQuantizeFeature(X[ulong(row1 + p.row_offset) * p.num_cols + col], cuts, fc.y);
  }
  keys2[(pb * p.num_features + lf) * p.width + lane] = ushort2(q0, q1);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prepare_quad_keys_tiled_v2(
    device const float* X          [[buffer(0)]],
    device const uint* features    [[buffer(1)]],
    device const uint2* feat_cuts  [[buffer(2)]],
    device const int* all_cuts     [[buffer(3)]],
    device ushort2* keys2          [[buffer(4)]],
    constant FastTreeParams& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]) {
  threadgroup float xtile[32][33];
  threadgroup uint col_cache[32];
  if (tid.y == 0u) {
    const uint lf = tgid.y * 32u + tid.x;
    col_cache[tid.x] = (lf < p.num_features) ? features[lf] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint lf_base = tgid.y * 32u, lane = tid.x;
  const ulong pb = tgid.x;
  ushort out_b[4][2];
  #pragma unroll
  for (uint sub = 0u; sub < 2u; ++sub) {
    const uint row_base = uint(pb * 2u + sub) * 32u, f_col = col_cache[tid.x];
    const bool f_valid = (lf_base + tid.x) < p.num_features;
    #pragma unroll
    for (uint r_off = tid.y; r_off < 32u; r_off += 8u) {
      const uint row = row_base + r_off;
      xtile[r_off][tid.x] =
          (f_valid && row < p.num_rows) ? X[ulong(row + p.row_offset) * p.num_cols + f_col] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = row_base + lane;
    #pragma unroll
    for (uint cs = 0u; cs < 4u; ++cs) {
      const uint f_off = tid.y + cs * 8u, lf = lf_base + f_off;
      ushort bin = 0;
      if (lf < p.num_features && row < p.num_rows) {
        const uint2 fc = feat_cuts[lf];
        bin = FastQuantizeFeature(xtile[lane][f_off], all_cuts + fc.x, fc.y);
      }
      out_b[cs][sub] = bin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma unroll
  for (uint cs = 0u; cs < 4u; ++cs) {
    const uint lf = lf_base + tid.y + cs * 8u;
    if (lf < p.num_features) {
      keys2[(pb * p.num_features + lf) * p.width + lane] = ushort2(out_b[cs][0], out_b[cs][1]);
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void prepare_quad_sums_v2(
    device const float* X        [[buffer(0)]],
    device const uint* features  [[buffer(1)]],
    device float* sums           [[buffer(2)]],
    device const uint4* t0_meta  [[buffer(3)]],
    device const uint* t0_cuts   [[buffer(4)]],
    device const float* t0_vals  [[buffer(5)]],
    constant FastTreeParams& p   [[buffer(6)]],
    uint2 id [[thread_position_in_grid]]) {
  const uint lane = id.x % kSimdWidth;
  const ulong pb = id.x / kSimdWidth;
  const uint cell = id.y;
  if (cell >= p.num_cells) return;
  const uint b0_idx = uint(pb * 2u);
  const uint b1_idx = b0_idx + 1u;
  float v0 = 0.0f, v1 = 0.0f;
  if (kFastHasT0) {
    const uint4 meta = t0_meta[cell];
    if (meta.x != 0xFFFFFFFFu) {
      const uint col = features[meta.x];
      const uint row0 = b0_idx * kSimdWidth + lane;
      const uint row1 = b1_idx * kSimdWidth + lane;
      v0 = FastEvalT0(X, row0, p.row_offset, p.num_cols, col, t0_cuts + meta.y, meta.z,
                      t0_vals, meta.w, p.num_rows);
      v1 = FastEvalT0(X, row1, p.row_offset, p.num_cols, col, t0_cuts + meta.y, meta.z,
                      t0_vals, meta.w, p.num_rows);
    }
  }
  const ulong off0 = (ulong(b0_idx) * p.num_cells + cell) * p.width + lane;
  const ulong off1 = (ulong(b1_idx) * p.num_cells + cell) * p.width + lane;
  sums[off0] = v0;
  sums[off1] = v1;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void finish_quad_v2(
    device const float* sums    [[buffer(0)]],
    device const int* cells     [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* phis          [[buffer(3)]],
    constant FastTreeParams& p  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  threadgroup int cell_cache[32];
  const uint row_block = tgid.y, col_base = tgid.x * 32u;
  const uint row_stride = p.num_groups * (p.num_cols + 1u);
  const uint lane = tid.x;
  if (tid.y == 0u) {
    const uint oc = col_base + lane;
    cell_cache[lane] = (oc < row_stride) ? cells[oc] : -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row_load = row_block * 32u + lane;
  const ulong sum_base = ulong(row_block) * p.num_cells * p.width + lane;
  #pragma unroll
  for (uint c_off = tid.y; c_off < 32u; c_off += 8u) {
    float v = 0.0f;
    if (row_load < p.num_rows) {
      const int cell = cell_cache[c_off];
      if (cell >= 0) {
        v = sums[sum_base + ulong(uint(cell)) * p.width];
      } else if (cell <= -2) {
        v = bias[uint(-2 - cell)];
      }
    }
    tile[c_off][lane] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint out_col = col_base + tid.x;
  if (out_col < row_stride) {
    #pragma unroll
    for (uint r_off = tid.y; r_off < 32u; r_off += 8u) {
      const uint row = row_block * 32u + r_off;
      if (row < p.num_rows) {
        phis[ulong(row + p.row_offset) * row_stride + out_col] = tile[tid.x][r_off];
      }
    }
  }
}

inline uint FastOpenBin16(uint bin, uint word) {
  return ((bin - (word >> 31)) >= (word & 0xFFFFu)) ? 1u : 0u;
}

inline uint FastSplitState16Raw(uint bin, uint w0, uint w1) {
  const uint lo = w0 & 0xFFFFu, cut_w = w0 >> 16, hi_w = w1 & 0xFFFFu, off = bin - lo;
  return (bin == 0u) ? (w1 >> 30) : (uint(off >= cut_w) + uint(off >= hi_w));
}

inline uint FastSplitState16Scaled(uint bin, uint w0, uint w1, uint stride) {
  return FastSplitState16Raw(bin, w0, w1) * stride;
}

template <uint R>
struct FastKeyLoader;

template <>
struct FastKeyLoader<1> {
  static inline void LoadBins(device const ushort2* x2, uint col, uint width, uint, uint odd,
                              thread uint (&b)[1]) {
    const ushort2 k2 = x2[col * width];
    b[0] = odd ? uint(k2.y) : uint(k2.x);
  }
  static inline void LoadOpenBit(device const ushort2* x2, uint word, uint width, uint, uint odd,
                                 uint bit, thread uint (&mask)[1]) {
    const uint col = (word >> 16) & 0x7FFFu;
    const ushort2 k2 = x2[col * width];
    mask[0] |= FastOpenBin16(odd ? uint(k2.y) : uint(k2.x), word) << bit;
  }
};

template <>
struct FastKeyLoader<2> {
  static inline void LoadBins(device const ushort2* x2, uint col, uint width, uint, uint,
                              thread uint (&b)[2]) {
    const ushort2 k2 = x2[col * width];
    b[0] = uint(k2.x);
    b[1] = uint(k2.y);
  }
  static inline void LoadOpenBit(device const ushort2* x2, uint word, uint width, uint, uint,
                                 uint bit, thread uint (&mask)[2]) {
    const uint col = (word >> 16) & 0x7FFFu;
    const ushort2 k2 = x2[col * width];
    mask[0] |= FastOpenBin16(uint(k2.x), word) << bit;
    mask[1] |= FastOpenBin16(uint(k2.y), word) << bit;
  }
};

template <>
struct FastKeyLoader<4> {
  static inline void LoadBins(device const ushort2* x2, uint col, uint width, uint num_features,
                              uint, thread uint (&b)[4]) {
    const ushort2 k2a = x2[col * width];
    const ushort2 k2b = x2[(col + num_features) * width];
    b[0] = uint(k2a.x);
    b[1] = uint(k2a.y);
    b[2] = uint(k2b.x);
    b[3] = uint(k2b.y);
  }
  static inline void LoadOpenBit(device const ushort2* x2, uint word, uint width,
                                 uint num_features, uint, uint bit, thread uint (&mask)[4]) {
    const uint col = (word >> 16) & 0x7FFFu;
    const ushort2 k2a = x2[col * width];
    const ushort2 k2b = x2[(col + num_features) * width];
    mask[0] |= FastOpenBin16(uint(k2a.x), word) << bit;
    mask[1] |= FastOpenBin16(uint(k2a.y), word) << bit;
    mask[2] |= FastOpenBin16(uint(k2b.x), word) << bit;
    mask[3] |= FastOpenBin16(uint(k2b.y), word) << bit;
  }
};

template <uint R>
inline void FastLoadBins(device const ushort2* x2, uint col, uint width, uint num_features,
                         uint odd, thread uint (&b)[R]) {
  FastKeyLoader<R>::LoadBins(x2, col, width, num_features, odd, b);
}

template <uint R>
inline void FastLoadOpenMaskBit(device const ushort2* x2, uint word, uint width, uint num_features,
                                uint odd, uint bit, thread uint (&mask)[R]) {
  FastKeyLoader<R>::LoadOpenBit(x2, word, width, num_features, odd, bit, mask);
}

inline uint FastUnpackStride(uint code, uint row_len) {
  const uint mult = (code <= 4u) ? code : ((code == 5u) ? 6u : 9u);
  return mult * row_len;
}

template <uint Q, uint R>
inline void FastOpenH3Impl(
    device const ushort2* keys2, device const uint4* stream, device const float* tables,
    device const uint* pieces, device atomic_float* sums, constant FastTreeParams& p,
    constant FastTreeQConst& qc, uint group, uint lane) {
  const uint block = group % p.num_blocks;
  const uint piece_idx = group / p.num_blocks;
  if (piece_idx >= p.num_pieces) return;
  if (block * kSimdWidth * R + lane >= p.num_rows) return;

  const ulong pb = (R == 1) ? ulong(block >> 1) : ((R == 2) ? ulong(block) : ulong(block) * 2ul);
  const uint odd = (R == 1) ? (block & 1u) : 0u;
  device const ushort2* x2 = keys2 + (pb * p.num_features) * p.width + lane;
  device atomic_float* out = sums + ulong(block) * R * p.num_cells * p.width + lane;
  device const uint4* next = stream + pieces[p.first_piece + piece_idx];

  float stack[kMaxStack + 1][R][Q];
  float P[R][Q], S[R][Q] = {};
  uint states[R] = {};
  uint depth = 0;

  for (;;) {
    const uint4 hdr = *(next++);
    const uint flags = hdr.x;
    uint nfin = flags & 0xFFu;
    while (nfin >= 2u) {
      const uint4 f2 = *(next++);
      for (uint fi = 0; fi < 2u; ++fi) {
        const uint tbl = fi == 0u ? f2.x : f2.z;
        const uint cw  = fi == 0u ? f2.y : f2.w;
        const uint cell = cw & 0xFFFFu, swap = (cw >> 30) & 1u;
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint st = states[r] & 1u;
          states[r] >>= 1;
          device const float* c = tables + tbl + st * Q;
          const bool hit_S = (st != swap);
          float phi = 0.0f;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float first = stack[depth][r][k], srk = S[r][k];
            phi = hit_S ? fma(srk, c[k], phi - first) : fma(first, c[k], phi - srk);
            S[r][k] = srk + first;
          }
          atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                    memory_order_relaxed);
        }
        --depth;
      }
      nfin -= 2u;
    }
    if (nfin != 0u) {
      const uint2 f1 = (next++)->xy;
      const uint cell = f1.y & 0xFFFFu, swap = (f1.y >> 30) & 1u;
      #pragma unroll
      for (uint r = 0; r < R; ++r) {
        const uint st = states[r] & 1u;
        states[r] >>= 1;
        device const float* c = tables + f1.x + st * Q;
        const bool hit_S = (st != swap);
        float phi = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float first = stack[depth][r][k], srk = S[r][k];
          phi = hit_S ? fma(srk, c[k], phi - first) : fma(first, c[k], phi - srk);
          S[r][k] = srk + first;
        }
        atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                  memory_order_relaxed);
      }
      --depth;
    }
    if (flags & kEndOfPiece) return;

    const bool fresh = (flags & kFreshTree) != 0u;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      #pragma unroll
      for (uint k = 0; k < Q; ++k) {
        const float second = stack[depth][r][k];
        stack[depth][r][k] = S[r][k];
        P[r][k] = fresh ? qc.weights[k] : second;
      }
    }

    for (uint n = (flags >> 8) & 0xFFu; n != 0u; --n) {
      const uint4 ent = *(next++);
      ++depth;
      uint gm[R] = {};
      FastLoadOpenMaskBit<R>(x2, ent.x, p.width, p.num_features, odd, 0u, gm);
      if (ent.w != 0u) {
        const float z0 = as_type<float>(ent.y), z1 = as_type<float>(ent.z);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          states[r] = (states[r] << 1) | gm[r];
          const float t0 = (gm[r] == 0u) ? 1.0f : 0.0f;
          const float t1 = (gm[r] == 1u) ? 1.0f : 0.0f;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float pk = P[r][k], sk = qc.s[k], tk = qc.t[k];
            stack[depth][r][k] = pk * fma(sk, z1, t1 * tk);
            P[r][k] = pk * fma(sk, z0, t0 * tk);
          }
        }
      } else {
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          states[r] = (states[r] << 1) | gm[r];
          device const float* factor = tables + ent.y + gm[r] * (2u * Q);
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            stack[depth][r][k] = P[r][k] * factor[Q + k];
            P[r][k] *= factor[k];
          }
        }
      }
    }

    if (flags & kFastIsOpenH2Blk) {
      const uint4 p0 = next[0];
      const uint c0 = hdr.y & 0xFFFFu, c1 = hdr.y >> 16, c2 = hdr.z & 0xFFFFu;
      device const uint4* blk = next;
      next += 4;
      uint mask[R] = {};
      FastLoadOpenMaskBit<R>(x2, p0.x, p.width, p.num_features, odd, 0u, mask);
      if (c1 != kFastNoCell) FastLoadOpenMaskBit<R>(x2, p0.y, p.width, p.num_features, odd, 1u, mask);
      if (c2 != kFastNoCell) FastLoadOpenMaskBit<R>(x2, p0.z, p.width, p.num_features, odd, 2u, mask);
      const float4 p2 = as_type<float4>(blk[1]);
      const float4 p3 = as_type<float4>(blk[2]);
      const float2 p4xy = as_type<float2>(blk[3].xy);
      const float A1 = fma(p2.z, p3.z, p2.w * p3.w);
      const float A2 = fma(p3.x, p4xy.x, p3.y * p4xy.y);
      const float a0 = fma(p2.x, A1, p2.y * A2);
      #pragma unroll
      for (uint r = 0; r < R; ++r) {
        float M0 = 0.0f, M1 = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float pk = P[r][k], sk = qc.s[k], tk = qc.t[k];
          M0 = fma(sk * sk, pk, M0);
          M1 = fma(sk * tk, pk, M1);
        }
        const uint m = mask[r], c_off = r * p.num_cells;
        const float eh1 = (m & 2u) ? p3.w : p3.z;
        const float eh2 = (m & 4u) ? p4xy.y : p4xy.x;
        if (c1 != kFastNoCell) {
          atomic_fetch_add_explicit(&out[(c1 + c_off) * p.width],
                                    (eh1 - A1) * (p2.x * M0 + ((m & 1u) ? 0.0f : M1)),
                                    memory_order_relaxed);
        }
        if (c2 != kFastNoCell) {
          atomic_fetch_add_explicit(&out[(c2 + c_off) * p.width],
                                    (eh2 - A2) * (p2.y * M0 + ((m & 1u) ? M1 : 0.0f)),
                                    memory_order_relaxed);
        }
        const float eB0 = fma(p2.x, eh1, p2.y * eh2);
        const float Ah = (m & 1u) ? A2 : A1;
        const float a2 = (m & 1u) ? eh2 : eh1;
        atomic_fetch_add_explicit(&out[(c0 + c_off) * p.width],
                                  fma(Ah - a0, M0, (a2 - eB0) * M1), memory_order_relaxed);
        if ((flags & kFastRootBlock) == 0u) {
          const float a1 = eB0 + Ah;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float sk = qc.s[k], tk = qc.t[k];
            S[r][k] = P[r][k] * fma(sk * sk, a0, fma(sk * tk, a1, tk * tk * a2));
          }
        }
      }
      continue;
    }

    const uint4 p0 = next[0], p1 = next[1];
    const uint c0 = hdr.y & 0xFFFFu, c1 = hdr.y >> 16;
    const uint c2 = hdr.z & 0xFFFFu, c3 = hdr.z >> 16;
    const uint c4 = hdr.w & 0xFFFFu, c5 = hdr.w >> 16, c6 = p0.w;

    uint mask[R] = {};
    FastLoadOpenMaskBit<R>(x2, p0.x, p.width, p.num_features, odd, 0u, mask);
    FastLoadOpenMaskBit<R>(x2, p0.y, p.width, p.num_features, odd, 1u, mask);
    FastLoadOpenMaskBit<R>(x2, p0.z, p.width, p.num_features, odd, 2u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.x, p.width, p.num_features, odd, 3u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.y, p.width, p.num_features, odd, 4u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.z, p.width, p.num_features, odd, 5u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.w, p.width, p.num_features, odd, 6u, mask);
    device const uint4* blk = next;
    next += 7;

    const float4 p2 = as_type<float4>(blk[2]);
    const float4 p3 = as_type<float4>(blk[3]);
    const float4 p4 = as_type<float4>(blk[4]);
    const float4 p5 = as_type<float4>(blk[5]);
    const float2 p6 = as_type<float2>(blk[6].xy);
    const float A1 = fma(p2.z, p3.z, p2.w * p3.w);
    const float A2 = fma(p3.x, p4.x, p3.y * p4.y);
    const float a0 = fma(p2.x, A1, p2.y * A2);

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      float M0 = 0.0f, M1 = 0.0f, M2 = 0.0f;
      #pragma unroll
      for (uint k = 0; k < Q; ++k) {
        const float4 b3 = qc.b3[k];
        const float pk = P[r][k];
        M0 = fma(b3.x, pk, M0);
        M1 = fma(b3.y, pk, M1);
        M2 = fma(b3.z, pk, M2);
      }
      const uint m = mask[r];
      const uint c_off = r * p.num_cells;

      const float M1_0 = p2.x * M0 + ((m & 1u) ? 0.0f : M1);
      const float M1_1 = p2.x * M1 + ((m & 1u) ? 0.0f : M2);
      const float h3 = (m & 8u) ? p4.w : p4.z;
      const float h4 = (m & 16u) ? p5.y : p5.x;
      if (c3 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c3 + c_off) * p.width],
                                  (h3 - p3.z) * (p2.z * M1_0 + ((m & 2u) ? 0.0f : M1_1)),
                                  memory_order_relaxed);
      }
      if (c4 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c4 + c_off) * p.width],
                                  (h4 - p3.w) * (p2.w * M1_0 + ((m & 2u) ? M1_1 : 0.0f)),
                                  memory_order_relaxed);
      }
      const float zh1 = fma(p2.z, h3, p2.w * h4);
      const float eh1 = (m & 2u) ? p3.w : p3.z;
      const float C1 = (m & 2u) ? h4 : h3;
      const float B1 = zh1 + eh1;
      if (c1 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c1 + c_off) * p.width],
                                  fma(eh1 - A1, M1_0, (C1 - zh1) * M1_1), memory_order_relaxed);
      }

      const float M2_0 = p2.y * M0 + ((m & 1u) ? M1 : 0.0f);
      const float M2_1 = p2.y * M1 + ((m & 1u) ? M2 : 0.0f);
      const float h5 = (m & 32u) ? p5.w : p5.z;
      const float h6 = (m & 64u) ? p6.y : p6.x;
      if (c5 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c5 + c_off) * p.width],
                                  (h5 - p4.x) * (p3.x * M2_0 + ((m & 4u) ? 0.0f : M2_1)),
                                  memory_order_relaxed);
      }
      if (c6 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c6 + c_off) * p.width],
                                  (h6 - p4.y) * (p3.y * M2_0 + ((m & 4u) ? M2_1 : 0.0f)),
                                  memory_order_relaxed);
      }
      const float zh2 = fma(p3.x, h5, p3.y * h6);
      const float eh2 = (m & 4u) ? p4.y : p4.x;
      const float C2 = (m & 4u) ? h6 : h5;
      const float B2 = zh2 + eh2;
      if (c2 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c2 + c_off) * p.width],
                                  fma(eh2 - A2, M2_0, (C2 - zh2) * M2_1), memory_order_relaxed);
      }

      const float eB0 = fma(p2.x, B1, p2.y * B2);
      const float eC0 = fma(p2.x, C1, p2.y * C2);
      const float Ah = (m & 1u) ? A2 : A1;
      const float Bh = (m & 1u) ? B2 : B1;
      const float a3 = (m & 1u) ? C2 : C1;
      atomic_fetch_add_explicit(&out[(c0 + c_off) * p.width],
                                fma(Ah - a0, M0, fma(Bh - eB0, M1, (a3 - eC0) * M2)),
                                memory_order_relaxed);

      if ((flags & kFastRootBlock) == 0u) {
        const float a1 = eB0 + Ah, a2 = eC0 + Bh;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float4 b3 = qc.b3[k];
          S[r][k] = P[r][k] * fma(b3.x, a0, fma(b3.y, a1, fma(b3.z, a2, b3.w * a3)));
        }
      }
    }
  }
}

template <uint Q, uint R, bool UsePair, bool UseCB>
inline void FastGenImpl(
    device const ushort2* keys2, device const uint4* stream, device const float* tables,
    device const uint* pieces, device atomic_float* sums, constant FastTreeParams& p,
    constant FastTreeQConst& qc, uint group, uint lane) {
  const uint block = group % p.num_blocks;
  const uint piece_idx = group / p.num_blocks;
  if (piece_idx >= p.num_pieces) return;
  if (block * kSimdWidth * R + lane >= p.num_rows) return;

  const ulong pb = (R == 1) ? ulong(block >> 1) : ((R == 2) ? ulong(block) : ulong(block) * 2ul);
  const uint odd = (R == 1) ? (block & 1u) : 0u;
  device const ushort2* x2 = keys2 + (pb * p.num_features) * p.width + lane;
  device atomic_float* out = sums + ulong(block) * R * p.num_cells * p.width + lane;
  device const uint4* next = stream + pieces[p.first_piece + piece_idx];

  float stack[kMaxStack + 1][R][Q];
  float P[R][Q], S[R][Q] = {};
  ulong states[R] = {};
  uint depth = 0;

  for (;;) {
    const uint4 hdr = *(next++);
    const uint flags = hdr.x;

    uint nfin = flags & 0xFFu;
    while (nfin >= 2u) {
      const uint4 f2 = *(next++);
      for (uint fi = 0; fi < 2u; ++fi) {
        const uint tbl = fi == 0u ? f2.x : f2.z;
        const uint cw  = fi == 0u ? f2.y : f2.w;
        const uint cell = cw & 0xFFFFu;
        if (cw & 0x80000000u) {
          const uint swap = (cw >> 30) & 1u;
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            const uint st = uint(states[r] & 3u);
            states[r] >>= 2;
            device const float* c = tables + tbl + st * Q;
            const bool hit_S = (st != swap);
            float phi = 0.0f;
            #pragma unroll
            for (uint k = 0; k < Q; ++k) {
              const float first = stack[depth][r][k], srk = S[r][k];
              phi = hit_S ? fma(srk, c[k], phi - first) : fma(first, c[k], phi - srk);
              S[r][k] = srk + first;
            }
            atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                      memory_order_relaxed);
          }
        } else {
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            device const float* c = tables + tbl + uint(states[r] & 3u) * (2u * Q);
            states[r] >>= 2;
            float phi = 0.0f;
            #pragma unroll
            for (uint k = 0; k < Q; ++k) {
              const float first = stack[depth][r][k];
              phi = fma(S[r][k], c[k], fma(first, c[Q + k], phi));
              S[r][k] += first;
            }
            atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                      memory_order_relaxed);
          }
        }
        --depth;
      }
      nfin -= 2u;
    }
    if (nfin != 0u) {
      const uint2 f1 = (next++)->xy;
      const uint cw = f1.y, cell = cw & 0xFFFFu;
      if (cw & 0x80000000u) {
        const uint swap = (cw >> 30) & 1u;
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint st = uint(states[r] & 3u);
          states[r] >>= 2;
          device const float* c = tables + f1.x + st * Q;
          const bool hit_S = (st != swap);
          float phi = 0.0f;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float first = stack[depth][r][k], srk = S[r][k];
            phi = hit_S ? fma(srk, c[k], phi - first) : fma(first, c[k], phi - srk);
            S[r][k] = srk + first;
          }
          atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                    memory_order_relaxed);
        }
      } else {
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          device const float* c = tables + f1.x + uint(states[r] & 3u) * (2u * Q);
          states[r] >>= 2;
          float phi = 0.0f;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float first = stack[depth][r][k];
            phi = fma(S[r][k], c[k], fma(first, c[Q + k], phi));
            S[r][k] += first;
          }
          atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                    memory_order_relaxed);
        }
      }
      --depth;
    }
    if (flags & kEndOfPiece) return;

    const bool fresh = (flags & kFreshTree) != 0u;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      #pragma unroll
      for (uint k = 0; k < Q; ++k) {
        const float second = stack[depth][r][k];
        stack[depth][r][k] = S[r][k];
        P[r][k] = fresh ? qc.weights[k] : second;
      }
    }

    for (uint n = (flags >> 8) & 0xFFu; n != 0u; --n) {
      const uint4 ent = *(next++);
      ++depth;
      if (ent.w != 0u) {
        uint gm[R] = {};
        FastLoadOpenMaskBit<R>(x2, ent.x, p.width, p.num_features, odd, 0u, gm);
        const float z0 = as_type<float>(ent.y), z1 = as_type<float>(ent.z);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          states[r] = (states[r] << 2) | gm[r];
          const float t0 = (gm[r] == 0u) ? 1.0f : 0.0f;
          const float t1 = (gm[r] == 1u) ? 1.0f : 0.0f;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float pk = P[r][k], sk = qc.s[k], tk = qc.t[k];
            stack[depth][r][k] = pk * fma(sk, z1, t1 * tk);
            P[r][k] = pk * fma(sk, z0, t0 * tk);
          }
        }
      } else {
        uint b[R];
        FastLoadBins<R>(x2, (ent.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint st = FastSplitState16Raw(b[r], ent.x, ent.y);
          states[r] = (states[r] << 2) | st;
          device const float* factor = tables + ent.z + st * (2u * Q);
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            stack[depth][r][k] = P[r][k] * factor[Q + k];
            P[r][k] *= factor[k];
          }
        }
      }
    }

    if (UsePair) {
      if (flags & (kFastIsPairBlk | kFastIsOpenPairBlk)) {
        const bool is_open0 = (flags & kFastIsOpenPairBlk) != 0u;
        const uint4 p0 = next[0], p1 = next[1];
        const uint ncL = UseCB ? (p1.w & 3u) : 3u;
        const uint ncR = UseCB ? ((p1.w >> 2) & 3u) : 3u;
        const uint row_lenL = UseCB ? ((ncL + 1u) * Q) : (4u * Q);
        const uint row_lenR = UseCB ? ((ncR + 1u) * Q) : (4u * Q);

        uint row0[R] = {};
        if (is_open0) {
          FastLoadOpenMaskBit<R>(x2, hdr.y, p.width, p.num_features, odd, 0u, row0);
        } else {
          uint b[R];
          FastLoadBins<R>(x2, (p0.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            row0[r] = hdr.y + FastSplitState16Scaled(b[r], p0.x, p0.y, 4u * Q);
          }
        }

        float phi0[R], sh_phi[R];
        // LEFT HALF
        {
          const uint cL_pack = p1.y >> 16;
          const uint sL0 = FastUnpackStride(cL_pack & 7u, row_lenL);
          const uint sL1 = FastUnpackStride((cL_pack >> 3) & 7u, row_lenL);
          const uint sL2 = FastUnpackStride((cL_pack >> 6) & 7u, row_lenL);
          const uint4 p2 = next[2], p3 = next[3];
          uint rowL[R];
          #pragma unroll
          for (uint r = 0; r < R; ++r) rowL[r] = p0.z;
          uint b[R];
          if (sL0 != 0u) {
            FastLoadBins<R>(x2, (p2.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
            #pragma unroll
            for (uint r = 0; r < R; ++r) rowL[r] += FastSplitState16Scaled(b[r], p2.x, p2.y, sL0);
          }
          if (sL1 != 0u) {
            FastLoadBins<R>(x2, (p2.w >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
            #pragma unroll
            for (uint r = 0; r < R; ++r) rowL[r] += FastSplitState16Scaled(b[r], p2.z, p2.w, sL1);
          }
          if (sL2 != 0u) {
            FastLoadBins<R>(x2, (p3.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
            #pragma unroll
            for (uint r = 0; r < R; ++r) rowL[r] += FastSplitState16Scaled(b[r], p3.x, p3.y, sL2);
          }
          const uint cL0 = hdr.z >> 16, cL1 = hdr.w & 0xFFFFu, cL2 = hdr.w >> 16;
          const float z0 = as_type<float>(p0.x);
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            device const float* cL = tables + rowL[r];
            float p0_acc = 0.0f, pL0 = 0.0f, pL1 = 0.0f, pL2 = 0.0f;
            if (is_open0) {
              const float efL = (row0[r] == 0u) ? (1.0f - z0) : (-z0);
              const bool hitL = (row0[r] == 0u);
              if (UseCB) {
                if (ncL == 1u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pks = pk * qc.s[k];
                    const float pL = hitL ? fma(pks, z0, pk * qc.t[k]) : (pks * z0), ck0 = cL[k];
                    S[r][k] = pL * ck0;
                    p0_acc = fma(pks, ck0, p0_acc);
                    pL0 = fma(pL, cL[Q + k], pL0);
                  }
                } else if (ncL == 2u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pks = pk * qc.s[k];
                    const float pL = hitL ? fma(pks, z0, pk * qc.t[k]) : (pks * z0), ck0 = cL[k];
                    S[r][k] = pL * ck0;
                    p0_acc = fma(pks, ck0, p0_acc);
                    pL0 = fma(pL, cL[Q + k], pL0);
                    pL1 = fma(pL, cL[2u * Q + k], pL1);
                  }
                } else {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pks = pk * qc.s[k];
                    const float pL = hitL ? fma(pks, z0, pk * qc.t[k]) : (pks * z0), ck0 = cL[k];
                    S[r][k] = pL * ck0;
                    p0_acc = fma(pks, ck0, p0_acc);
                    pL0 = fma(pL, cL[Q + k], pL0);
                    pL1 = fma(pL, cL[2u * Q + k], pL1);
                    pL2 = fma(pL, cL[3u * Q + k], pL2);
                  }
                }
              } else {
                #pragma unroll
                for (uint k = 0; k < Q; ++k) {
                  const float pk = P[r][k], pks = pk * qc.s[k];
                  const float pL = hitL ? fma(pks, z0, pk * qc.t[k]) : (pks * z0), ck0 = cL[k];
                  S[r][k] = pL * ck0;
                  p0_acc = fma(pks, ck0, p0_acc);
                  pL0 = fma(pL, cL[Q + k], pL0);
                  pL1 = fma(pL, cL[2u * Q + k], pL1);
                  pL2 = fma(pL, cL[3u * Q + k], pL2);
                }
              }
              p0_acc *= efL;
            } else {
              device const float* t0 = tables + row0[r];
              if (UseCB) {
                if (ncL == 1u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pL = pk * t0[k], ck0 = cL[k];
                    S[r][k] = pL * ck0;
                    p0_acc = fma(pk * t0[2u * Q + k], ck0, p0_acc);
                    pL0 = fma(pL, cL[Q + k], pL0);
                  }
                } else if (ncL == 2u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pL = pk * t0[k], ck0 = cL[k];
                    S[r][k] = pL * ck0;
                    p0_acc = fma(pk * t0[2u * Q + k], ck0, p0_acc);
                    pL0 = fma(pL, cL[Q + k], pL0);
                    pL1 = fma(pL, cL[2u * Q + k], pL1);
                  }
                } else {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pL = pk * t0[k], ck0 = cL[k];
                    S[r][k] = pL * ck0;
                    p0_acc = fma(pk * t0[2u * Q + k], ck0, p0_acc);
                    pL0 = fma(pL, cL[Q + k], pL0);
                    pL1 = fma(pL, cL[2u * Q + k], pL1);
                    pL2 = fma(pL, cL[3u * Q + k], pL2);
                  }
                }
              } else {
                #pragma unroll
                for (uint k = 0; k < Q; ++k) {
                  const float pk = P[r][k], pL = pk * t0[k], ck0 = cL[k];
                  S[r][k] = pL * ck0;
                  p0_acc = fma(pk * t0[2u * Q + k], ck0, p0_acc);
                  pL0 = fma(pL, cL[Q + k], pL0);
                  pL1 = fma(pL, cL[2u * Q + k], pL1);
                  pL2 = fma(pL, cL[3u * Q + k], pL2);
                }
              }
            }
            const uint c_off = r * p.num_cells;
            if (cL0 == kFastFoldC0) p0_acc += pL0;
            else if (cL0 != kFastNoCell) {
              atomic_fetch_add_explicit(&out[(cL0 + c_off) * p.width], pL0, memory_order_relaxed);
            }
            if (cL1 == kFastFoldSh) {
              sh_phi[r] = pL1;
            } else {
              sh_phi[r] = 0.0f;
              if (cL1 != kFastNoCell) {
                atomic_fetch_add_explicit(&out[(cL1 + c_off) * p.width], pL1,
                                          memory_order_relaxed);
              }
            }
            if (cL2 != kFastNoCell) {
              atomic_fetch_add_explicit(&out[(cL2 + c_off) * p.width], pL2, memory_order_relaxed);
            }
            phi0[r] = p0_acc;
          }
        }

        // RIGHT HALF
        {
          const uint cR_pack = p1.z;
          const uint sR0 = FastUnpackStride(cR_pack & 7u, row_lenR);
          const uint sR1 = FastUnpackStride((cR_pack >> 3) & 7u, row_lenR);
          const uint sR2 = FastUnpackStride((cR_pack >> 6) & 7u, row_lenR);
          const uint4 p3 = next[3], p4 = next[4];
          uint rowR[R];
          #pragma unroll
          for (uint r = 0; r < R; ++r) rowR[r] = p0.w;
          uint b[R];
          if (sR0 != 0u) {
            FastLoadBins<R>(x2, (p3.w >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
            #pragma unroll
            for (uint r = 0; r < R; ++r) rowR[r] += FastSplitState16Scaled(b[r], p3.z, p3.w, sR0);
          }
          if (sR1 != 0u) {
            FastLoadBins<R>(x2, (p4.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
            #pragma unroll
            for (uint r = 0; r < R; ++r) rowR[r] += FastSplitState16Scaled(b[r], p4.x, p4.y, sR1);
          }
          if (sR2 != 0u) {
            FastLoadBins<R>(x2, (p4.w >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
            #pragma unroll
            for (uint r = 0; r < R; ++r) rowR[r] += FastSplitState16Scaled(b[r], p4.z, p4.w, sR2);
          }
          const uint c0 = hdr.z & 0xFFFFu;
          const uint cR0 = p1.x & 0xFFFFu, cR1 = p1.x >> 16, cR2 = p1.y & 0xFFFFu;
          const float z1 = as_type<float>(p0.y);
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            device const float* cR = tables + rowR[r];
            float p0_acc = phi0[r], pR0 = 0.0f, pR1 = 0.0f, pR2 = 0.0f;
            if (is_open0) {
              const float efR = (row0[r] == 1u) ? (1.0f - z1) : (-z1);
              const bool hitR = (row0[r] == 1u);
              float p0_r = 0.0f;
              if (UseCB) {
                if (ncR == 1u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pks = pk * qc.s[k];
                    const float pR = hitR ? fma(pks, z1, pk * qc.t[k]) : (pks * z1), ck0 = cR[k];
                    S[r][k] = fma(pR, ck0, S[r][k]);
                    p0_r = fma(pks, ck0, p0_r);
                    pR0 = fma(pR, cR[Q + k], pR0);
                  }
                } else if (ncR == 2u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pks = pk * qc.s[k];
                    const float pR = hitR ? fma(pks, z1, pk * qc.t[k]) : (pks * z1), ck0 = cR[k];
                    S[r][k] = fma(pR, ck0, S[r][k]);
                    p0_r = fma(pks, ck0, p0_r);
                    pR0 = fma(pR, cR[Q + k], pR0);
                    pR1 = fma(pR, cR[2u * Q + k], pR1);
                  }
                } else {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pks = pk * qc.s[k];
                    const float pR = hitR ? fma(pks, z1, pk * qc.t[k]) : (pks * z1), ck0 = cR[k];
                    S[r][k] = fma(pR, ck0, S[r][k]);
                    p0_r = fma(pks, ck0, p0_r);
                    pR0 = fma(pR, cR[Q + k], pR0);
                    pR1 = fma(pR, cR[2u * Q + k], pR1);
                    pR2 = fma(pR, cR[3u * Q + k], pR2);
                  }
                }
              } else {
                #pragma unroll
                for (uint k = 0; k < Q; ++k) {
                  const float pk = P[r][k], pks = pk * qc.s[k];
                  const float pR = hitR ? fma(pks, z1, pk * qc.t[k]) : (pks * z1), ck0 = cR[k];
                  S[r][k] = fma(pR, ck0, S[r][k]);
                  p0_r = fma(pks, ck0, p0_r);
                  pR0 = fma(pR, cR[Q + k], pR0);
                  pR1 = fma(pR, cR[2u * Q + k], pR1);
                  pR2 = fma(pR, cR[3u * Q + k], pR2);
                }
              }
              p0_acc = fma(efR, p0_r, p0_acc);
            } else {
              device const float* t0 = tables + row0[r];
              if (UseCB) {
                if (ncR == 1u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pR = pk * t0[Q + k], ck0 = cR[k];
                    S[r][k] = fma(pR, ck0, S[r][k]);
                    p0_acc = fma(pk * t0[3u * Q + k], ck0, p0_acc);
                    pR0 = fma(pR, cR[Q + k], pR0);
                  }
                } else if (ncR == 2u) {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pR = pk * t0[Q + k], ck0 = cR[k];
                    S[r][k] = fma(pR, ck0, S[r][k]);
                    p0_acc = fma(pk * t0[3u * Q + k], ck0, p0_acc);
                    pR0 = fma(pR, cR[Q + k], pR0);
                    pR1 = fma(pR, cR[2u * Q + k], pR1);
                  }
                } else {
                  #pragma unroll
                  for (uint k = 0; k < Q; ++k) {
                    const float pk = P[r][k], pR = pk * t0[Q + k], ck0 = cR[k];
                    S[r][k] = fma(pR, ck0, S[r][k]);
                    p0_acc = fma(pk * t0[3u * Q + k], ck0, p0_acc);
                    pR0 = fma(pR, cR[Q + k], pR0);
                    pR1 = fma(pR, cR[2u * Q + k], pR1);
                    pR2 = fma(pR, cR[3u * Q + k], pR2);
                  }
                }
              } else {
                #pragma unroll
                for (uint k = 0; k < Q; ++k) {
                  const float pk = P[r][k], pR = pk * t0[Q + k], ck0 = cR[k];
                  S[r][k] = fma(pR, ck0, S[r][k]);
                  p0_acc = fma(pk * t0[3u * Q + k], ck0, p0_acc);
                  pR0 = fma(pR, cR[Q + k], pR0);
                  pR1 = fma(pR, cR[2u * Q + k], pR1);
                  pR2 = fma(pR, cR[3u * Q + k], pR2);
                }
              }
            }
            const uint c_off = r * p.num_cells;
            if (cR0 == kFastFoldC0) p0_acc += pR0;
            else if (cR0 != kFastNoCell) {
              atomic_fetch_add_explicit(&out[(cR0 + c_off) * p.width], pR0, memory_order_relaxed);
            }
            atomic_fetch_add_explicit(&out[(c0 + c_off) * p.width], p0_acc, memory_order_relaxed);
            if (cR1 != kFastNoCell) {
              atomic_fetch_add_explicit(&out[(cR1 + c_off) * p.width], pR1 + sh_phi[r],
                                        memory_order_relaxed);
            }
            if (cR2 != kFastNoCell) {
              atomic_fetch_add_explicit(&out[(cR2 + c_off) * p.width], pR2, memory_order_relaxed);
            }
          }
        }
        next += 5;
        continue;
      }
    }

    const uint nc = UseCB ? ((flags >> kFastB3NcShift) & 3u) : 3u;
    const uint row_len = UseCB ? ((nc + 1u) * Q) : (4u * Q);
    const uint c_pack = hdr.w >> 16;
    const uint st0 = FastUnpackStride(c_pack & 7u, row_len);
    const uint st1 = FastUnpackStride((c_pack >> 3) & 7u, row_len);
    const uint st2 = FastUnpackStride((c_pack >> 6) & 7u, row_len);
    const uint4 blk0 = next[0], blk1 = next[1];
    next += 2;
    uint row[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) row[r] = hdr.y;
    {
      uint b[R];
      FastLoadBins<R>(x2, (blk0.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
      #pragma unroll
      for (uint r = 0; r < R; ++r) row[r] += FastSplitState16Scaled(b[r], blk0.x, blk0.y, st0);
      if (st1 != 0u) {
        FastLoadBins<R>(x2, (blk0.w >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
        #pragma unroll
        for (uint r = 0; r < R; ++r) row[r] += FastSplitState16Scaled(b[r], blk0.z, blk0.w, st1);
      }
      if (st2 != 0u) {
        FastLoadBins<R>(x2, (blk1.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
        #pragma unroll
        for (uint r = 0; r < R; ++r) row[r] += FastSplitState16Scaled(b[r], blk1.x, blk1.y, st2);
      }
    }
    const uint cell0 = hdr.z & 0xFFFFu, cell1 = hdr.z >> 16, cell2 = hdr.w & 0xFFFFu;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      device const float* c = tables + row[r];
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
      if (UseCB) {
        if (nc == 1u) {
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float pk = P[r][k];
            S[r][k] = pk * c[k];
            p0 = fma(pk, c[Q + k], p0);
          }
        } else if (nc == 2u) {
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float pk = P[r][k];
            S[r][k] = pk * c[k];
            p0 = fma(pk, c[Q + k], p0);
            p1 = fma(pk, c[2u * Q + k], p1);
          }
        } else {
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float pk = P[r][k];
            S[r][k] = pk * c[k];
            p0 = fma(pk, c[Q + k], p0);
            p1 = fma(pk, c[2u * Q + k], p1);
            p2 = fma(pk, c[3u * Q + k], p2);
          }
        }
      } else {
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float pk = P[r][k];
          S[r][k] = pk * c[k];
          p0 = fma(pk, c[Q + k], p0);
          p1 = fma(pk, c[2u * Q + k], p1);
          p2 = fma(pk, c[3u * Q + k], p2);
        }
      }
      const uint c_off = r * p.num_cells;
      atomic_fetch_add_explicit(&out[(cell0 + c_off) * p.width], p0, memory_order_relaxed);
      if (cell1 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(cell1 + c_off) * p.width], p1, memory_order_relaxed);
      }
      if (cell2 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(cell2 + c_off) * p.width], p2, memory_order_relaxed);
      }
    }
  }
}

#define FAST_DGEN(QVAL, RVAL)                                                                     \
  if (kFastUsePair) {                                                                             \
    if (kFastUseCB) FastGenImpl<QVAL, RVAL, true, true>(keys2, stream, tables, pieces, sums, p, qc, group, lane); \
    else            FastGenImpl<QVAL, RVAL, true, false>(keys2, stream, tables, pieces, sums, p, qc, group, lane); \
  } else {                                                                                        \
    if (kFastUseCB) FastGenImpl<QVAL, RVAL, false, true>(keys2, stream, tables, pieces, sums, p, qc, group, lane); \
    else            FastGenImpl<QVAL, RVAL, false, false>(keys2, stream, tables, pieces, sums, p, qc, group, lane); \
  }

[[max_total_threads_per_threadgroup(128)]]
kernel void quad_trees_oh3(
    device const ushort2* keys2   [[buffer(0)]],
    device const uint4* stream    [[buffer(1)]],
    device const float* tables    [[buffer(2)]],
    device const uint* pieces     [[buffer(3)]],
    device atomic_float* sums     [[buffer(4)]],
    constant FastTreeParams& p    [[buffer(5)]],
    constant FastTreeQConst& qc   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs  [[simdgroups_per_threadgroup]]) {
  const uint group = tgid * sgs + sg;
  if (kFastR == 4u) {
    if (kFastQ == 1u)      FastOpenH3Impl<1, 4>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 2u) FastOpenH3Impl<2, 4>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 3u) FastOpenH3Impl<3, 4>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else                   FastOpenH3Impl<4, 4>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
  } else if (kFastR == 2u) {
    if (kFastQ == 1u)      FastOpenH3Impl<1, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 2u) FastOpenH3Impl<2, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 3u) FastOpenH3Impl<3, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 4u) FastOpenH3Impl<4, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 5u) FastOpenH3Impl<5, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else                   FastOpenH3Impl<6, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
  } else {
    if (kFastQ == 1u)       FastOpenH3Impl<1, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 2u)  FastOpenH3Impl<2, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 3u)  FastOpenH3Impl<3, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 4u)  FastOpenH3Impl<4, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 5u)  FastOpenH3Impl<5, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 6u)  FastOpenH3Impl<6, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 7u)  FastOpenH3Impl<7, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 8u)  FastOpenH3Impl<8, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 9u)  FastOpenH3Impl<9, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 10u) FastOpenH3Impl<10, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 11u) FastOpenH3Impl<11, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 12u) FastOpenH3Impl<12, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else                    FastOpenH3Impl<16, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void quad_trees_gen(
    device const ushort2* keys2   [[buffer(0)]],
    device const uint4* stream    [[buffer(1)]],
    device const float* tables    [[buffer(2)]],
    device const uint* pieces     [[buffer(3)]],
    device atomic_float* sums     [[buffer(4)]],
    constant FastTreeParams& p    [[buffer(5)]],
    constant FastTreeQConst& qc   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs  [[simdgroups_per_threadgroup]]) {
  const uint group = tgid * sgs + sg;
  if (kFastR == 4u) {
    if (kFastQ == 1u) { FAST_DGEN(1, 4); }
    else              { FAST_DGEN(2, 4); }
  } else if (kFastR == 2u) {
    if (kFastQ == 1u)      { FAST_DGEN(1, 2); }
    else if (kFastQ == 2u) { FAST_DGEN(2, 2); }
    else if (kFastQ == 3u) { FAST_DGEN(3, 2); }
    else if (kFastQ == 4u) { FAST_DGEN(4, 2); }
    else if (kFastQ == 5u) { FAST_DGEN(5, 2); }
    else                   { FAST_DGEN(6, 2); }
  } else {
    if (kFastQ == 1u)       { FAST_DGEN(1, 1); }
    else if (kFastQ == 2u)  { FAST_DGEN(2, 1); }
    else if (kFastQ == 3u)  { FAST_DGEN(3, 1); }
    else if (kFastQ == 4u)  { FAST_DGEN(4, 1); }
    else if (kFastQ == 5u)  { FAST_DGEN(5, 1); }
    else if (kFastQ == 6u)  { FAST_DGEN(6, 1); }
    else if (kFastQ == 7u)  { FAST_DGEN(7, 1); }
    else if (kFastQ == 8u)  { FAST_DGEN(8, 1); }
    else if (kFastQ == 9u)  { FAST_DGEN(9, 1); }
    else if (kFastQ == 10u) { FAST_DGEN(10, 1); }
    else if (kFastQ == 11u) { FAST_DGEN(11, 1); }
    else if (kFastQ == 12u) { FAST_DGEN(12, 1); }
    else                    { FAST_DGEN(16, 1); }
  }
}
#undef FAST_DGEN

// Lean zero-duplication hybrid: OpenH3 / compact OpenH2 on all-open subtrees, tiny B3 on
// closed leaf blocks (no H3-PAIR -> zero register bloat).
template <uint Q, uint R>
inline void FastHybridOH3B3Impl(
    device const ushort2* keys2, device const uint4* stream, device const float* tables,
    device const uint* pieces, device atomic_float* sums, constant FastTreeParams& p,
    constant FastTreeQConst& qc, uint group, uint lane) {
  const uint block = group % p.num_blocks;
  const uint piece_idx = group / p.num_blocks;
  if (piece_idx >= p.num_pieces) return;
  if (block * kSimdWidth * R + lane >= p.num_rows) return;

  const ulong pb = (R == 1) ? ulong(block >> 1) : ((R == 2) ? ulong(block) : ulong(block) * 2ul);
  const uint odd = (R == 1) ? (block & 1u) : 0u;
  device const ushort2* x2 = keys2 + (pb * p.num_features) * p.width + lane;
  device atomic_float* out = sums + ulong(block) * R * p.num_cells * p.width + lane;
  device const uint4* next = stream + pieces[p.first_piece + piece_idx];

  float stack[kMaxStack + 1][R][Q];
  float P[R][Q], S[R][Q] = {};
  ulong states[R] = {};
  uint depth = 0;

  for (;;) {
    const uint4 hdr = *(next++);
    const uint flags = hdr.x;
    uint nfin = flags & 0xFFu;
    while (nfin != 0u) {
      const uint4 f2 = *(next++);
      const uint cnt = (nfin >= 2u) ? 2u : 1u;
      for (uint fi = 0; fi < cnt; ++fi) {
        const uint tbl = fi == 0u ? f2.x : f2.z;
        const uint cw  = fi == 0u ? f2.y : f2.w;
        const uint cell = cw & 0xFFFFu;
        if (cw & 0x80000000u) {
          const uint swap = (cw >> 30) & 1u;
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            const uint st = uint(states[r] & 3u);
            states[r] >>= 2;
            device const float* c = tables + tbl + st * Q;
            const bool hit_S = (st != swap);
            float phi = 0.0f;
            #pragma unroll
            for (uint k = 0; k < Q; ++k) {
              const float first = stack[depth][r][k], srk = S[r][k];
              phi = hit_S ? fma(srk, c[k], phi - first) : fma(first, c[k], phi - srk);
              S[r][k] = srk + first;
            }
            atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                      memory_order_relaxed);
          }
        } else {
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            device const float* c = tables + tbl + uint(states[r] & 3u) * (2u * Q);
            states[r] >>= 2;
            float phi = 0.0f;
            #pragma unroll
            for (uint k = 0; k < Q; ++k) {
              const float first = stack[depth][r][k];
              phi = fma(S[r][k], c[k], fma(first, c[Q + k], phi));
              S[r][k] += first;
            }
            atomic_fetch_add_explicit(&out[(cell + r * p.num_cells) * p.width], phi,
                                      memory_order_relaxed);
          }
        }
        --depth;
      }
      nfin -= cnt;
    }
    if (flags & kEndOfPiece) return;

    const bool fresh = (flags & kFreshTree) != 0u;
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      #pragma unroll
      for (uint k = 0; k < Q; ++k) {
        const float second = stack[depth][r][k];
        stack[depth][r][k] = S[r][k];
        P[r][k] = fresh ? qc.weights[k] : second;
      }
    }

    for (uint n = (flags >> 8) & 0xFFu; n != 0u; --n) {
      const uint4 ent = *(next++);
      ++depth;
      if (ent.w != 0u) {
        uint gm[R] = {};
        FastLoadOpenMaskBit<R>(x2, ent.x, p.width, p.num_features, odd, 0u, gm);
        const float z0 = as_type<float>(ent.y), z1 = as_type<float>(ent.z);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          states[r] = (states[r] << 2) | gm[r];
          const float t0 = (gm[r] == 0u) ? 1.0f : 0.0f;
          const float t1 = (gm[r] == 1u) ? 1.0f : 0.0f;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float pk = P[r][k], sk = qc.s[k], tk = qc.t[k];
            stack[depth][r][k] = pk * fma(sk, z1, t1 * tk);
            P[r][k] = pk * fma(sk, z0, t0 * tk);
          }
        }
      } else {
        uint b[R];
        FastLoadBins<R>(x2, (ent.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint st = FastSplitState16Raw(b[r], ent.x, ent.y);
          states[r] = (states[r] << 2) | st;
          device const float* factor = tables + ent.z + st * (2u * Q);
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            stack[depth][r][k] = P[r][k] * factor[Q + k];
            P[r][k] *= factor[k];
          }
        }
      }
    }

    if (flags & kFastIsB3Blk) {
      const uint row_len = 4u * Q;
      const uint c_pack = hdr.w >> 16;
      const uint st0 = FastUnpackStride(c_pack & 7u, row_len);
      const uint st1 = FastUnpackStride((c_pack >> 3) & 7u, row_len);
      const uint st2 = FastUnpackStride((c_pack >> 6) & 7u, row_len);
      const uint4 blk0 = next[0], blk1 = next[1];
      next += 2;
      uint row[R];
      #pragma unroll
      for (uint r = 0; r < R; ++r) row[r] = hdr.y;
      uint b[R];
      FastLoadBins<R>(x2, (blk0.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
      #pragma unroll
      for (uint r = 0; r < R; ++r) row[r] += FastSplitState16Scaled(b[r], blk0.x, blk0.y, st0);
      if (st1 != 0u) {
        FastLoadBins<R>(x2, (blk0.w >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
        #pragma unroll
        for (uint r = 0; r < R; ++r) row[r] += FastSplitState16Scaled(b[r], blk0.z, blk0.w, st1);
      }
      if (st2 != 0u) {
        FastLoadBins<R>(x2, (blk1.y >> 16) & 0x3FFFu, p.width, p.num_features, odd, b);
        #pragma unroll
        for (uint r = 0; r < R; ++r) row[r] += FastSplitState16Scaled(b[r], blk1.x, blk1.y, st2);
      }
      const uint cell0 = hdr.z & 0xFFFFu, cell1 = hdr.z >> 16, cell2 = hdr.w & 0xFFFFu;
      #pragma unroll
      for (uint r = 0; r < R; ++r) {
        device const float* c = tables + row[r];
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float pk = P[r][k];
          S[r][k] = pk * c[k];
          p0 = fma(pk, c[Q + k], p0);
          p1 = fma(pk, c[2u * Q + k], p1);
          p2 = fma(pk, c[3u * Q + k], p2);
        }
        const uint c_off = r * p.num_cells;
        atomic_fetch_add_explicit(&out[(cell0 + c_off) * p.width], p0, memory_order_relaxed);
        if (cell1 != kFastNoCell) {
          atomic_fetch_add_explicit(&out[(cell1 + c_off) * p.width], p1, memory_order_relaxed);
        }
        if (cell2 != kFastNoCell) {
          atomic_fetch_add_explicit(&out[(cell2 + c_off) * p.width], p2, memory_order_relaxed);
        }
      }
      continue;
    }

    if (flags & kFastIsOpenH2Blk) {
      const uint4 p0 = next[0];
      const uint c0 = hdr.y & 0xFFFFu, c1 = hdr.y >> 16, c2 = hdr.z & 0xFFFFu;
      device const uint4* blk = next;
      next += 4;
      uint mask[R] = {};
      FastLoadOpenMaskBit<R>(x2, p0.x, p.width, p.num_features, odd, 0u, mask);
      if (c1 != kFastNoCell) FastLoadOpenMaskBit<R>(x2, p0.y, p.width, p.num_features, odd, 1u, mask);
      if (c2 != kFastNoCell) FastLoadOpenMaskBit<R>(x2, p0.z, p.width, p.num_features, odd, 2u, mask);
      const float4 p2 = as_type<float4>(blk[1]);
      const float4 p3 = as_type<float4>(blk[2]);
      const float2 p4xy = as_type<float2>(blk[3].xy);
      const float A1 = fma(p2.z, p3.z, p2.w * p3.w);
      const float A2 = fma(p3.x, p4xy.x, p3.y * p4xy.y);
      const float a0 = fma(p2.x, A1, p2.y * A2);
      #pragma unroll
      for (uint r = 0; r < R; ++r) {
        float M0 = 0.0f, M1 = 0.0f;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float pk = P[r][k], sk = qc.s[k], tk = qc.t[k];
          M0 = fma(sk * sk, pk, M0);
          M1 = fma(sk * tk, pk, M1);
        }
        const uint m = mask[r], c_off = r * p.num_cells;
        const float eh1 = (m & 2u) ? p3.w : p3.z;
        const float eh2 = (m & 4u) ? p4xy.y : p4xy.x;
        if (c1 != kFastNoCell) {
          atomic_fetch_add_explicit(&out[(c1 + c_off) * p.width],
                                    (eh1 - A1) * (p2.x * M0 + ((m & 1u) ? 0.0f : M1)),
                                    memory_order_relaxed);
        }
        if (c2 != kFastNoCell) {
          atomic_fetch_add_explicit(&out[(c2 + c_off) * p.width],
                                    (eh2 - A2) * (p2.y * M0 + ((m & 1u) ? M1 : 0.0f)),
                                    memory_order_relaxed);
        }
        const float eB0 = fma(p2.x, eh1, p2.y * eh2);
        const float Ah = (m & 1u) ? A2 : A1;
        const float a2 = (m & 1u) ? eh2 : eh1;
        atomic_fetch_add_explicit(&out[(c0 + c_off) * p.width],
                                  fma(Ah - a0, M0, (a2 - eB0) * M1), memory_order_relaxed);
        if ((flags & kFastRootBlock) == 0u) {
          const float a1 = eB0 + Ah;
          #pragma unroll
          for (uint k = 0; k < Q; ++k) {
            const float sk = qc.s[k], tk = qc.t[k];
            S[r][k] = P[r][k] * fma(sk * sk, a0, fma(sk * tk, a1, tk * tk * a2));
          }
        }
      }
      continue;
    }

    const uint4 p0 = next[0], p1 = next[1];
    const uint c0 = hdr.y & 0xFFFFu, c1 = hdr.y >> 16;
    const uint c2 = hdr.z & 0xFFFFu, c3 = hdr.z >> 16;
    const uint c4 = hdr.w & 0xFFFFu, c5 = hdr.w >> 16, c6 = p0.w;
    uint mask[R] = {};
    FastLoadOpenMaskBit<R>(x2, p0.x, p.width, p.num_features, odd, 0u, mask);
    FastLoadOpenMaskBit<R>(x2, p0.y, p.width, p.num_features, odd, 1u, mask);
    FastLoadOpenMaskBit<R>(x2, p0.z, p.width, p.num_features, odd, 2u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.x, p.width, p.num_features, odd, 3u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.y, p.width, p.num_features, odd, 4u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.z, p.width, p.num_features, odd, 5u, mask);
    FastLoadOpenMaskBit<R>(x2, p1.w, p.width, p.num_features, odd, 6u, mask);
    device const uint4* blk = next;
    next += 7;

    const float4 p2 = as_type<float4>(blk[2]);
    const float4 p3 = as_type<float4>(blk[3]);
    const float4 p4 = as_type<float4>(blk[4]);
    const float4 p5 = as_type<float4>(blk[5]);
    const float2 p6 = as_type<float2>(blk[6].xy);
    const float A1 = fma(p2.z, p3.z, p2.w * p3.w);
    const float A2 = fma(p3.x, p4.x, p3.y * p4.y);
    const float a0 = fma(p2.x, A1, p2.y * A2);

    #pragma unroll
    for (uint r = 0; r < R; ++r) {
      float M0 = 0.0f, M1 = 0.0f, M2 = 0.0f;
      #pragma unroll
      for (uint k = 0; k < Q; ++k) {
        const float4 b3 = qc.b3[k];
        const float pk = P[r][k];
        M0 = fma(b3.x, pk, M0);
        M1 = fma(b3.y, pk, M1);
        M2 = fma(b3.z, pk, M2);
      }
      const uint m = mask[r], c_off = r * p.num_cells;
      const float M1_0 = p2.x * M0 + ((m & 1u) ? 0.0f : M1);
      const float M1_1 = p2.x * M1 + ((m & 1u) ? 0.0f : M2);
      const float h3 = (m & 8u) ? p4.w : p4.z;
      const float h4 = (m & 16u) ? p5.y : p5.x;
      if (c3 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c3 + c_off) * p.width],
                                  (h3 - p3.z) * (p2.z * M1_0 + ((m & 2u) ? 0.0f : M1_1)),
                                  memory_order_relaxed);
      }
      if (c4 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c4 + c_off) * p.width],
                                  (h4 - p3.w) * (p2.w * M1_0 + ((m & 2u) ? M1_1 : 0.0f)),
                                  memory_order_relaxed);
      }
      const float zh1 = fma(p2.z, h3, p2.w * h4);
      const float eh1 = (m & 2u) ? p3.w : p3.z;
      const float C1 = (m & 2u) ? h4 : h3;
      const float B1 = zh1 + eh1;
      if (c1 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c1 + c_off) * p.width],
                                  fma(eh1 - A1, M1_0, (C1 - zh1) * M1_1), memory_order_relaxed);
      }
      const float M2_0 = p2.y * M0 + ((m & 1u) ? M1 : 0.0f);
      const float M2_1 = p2.y * M1 + ((m & 1u) ? M2 : 0.0f);
      const float h5 = (m & 32u) ? p5.w : p5.z;
      const float h6 = (m & 64u) ? p6.y : p6.x;
      if (c5 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c5 + c_off) * p.width],
                                  (h5 - p4.x) * (p3.x * M2_0 + ((m & 4u) ? 0.0f : M2_1)),
                                  memory_order_relaxed);
      }
      if (c6 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c6 + c_off) * p.width],
                                  (h6 - p4.y) * (p3.y * M2_0 + ((m & 4u) ? M2_1 : 0.0f)),
                                  memory_order_relaxed);
      }
      const float zh2 = fma(p3.x, h5, p3.y * h6);
      const float eh2 = (m & 4u) ? p4.y : p4.x;
      const float C2 = (m & 4u) ? h6 : h5;
      const float B2 = zh2 + eh2;
      if (c2 != kFastNoCell) {
        atomic_fetch_add_explicit(&out[(c2 + c_off) * p.width],
                                  fma(eh2 - A2, M2_0, (C2 - zh2) * M2_1), memory_order_relaxed);
      }
      const float eB0 = fma(p2.x, B1, p2.y * B2);
      const float eC0 = fma(p2.x, C1, p2.y * C2);
      const float Ah = (m & 1u) ? A2 : A1;
      const float Bh = (m & 1u) ? B2 : B1;
      const float a3 = (m & 1u) ? C2 : C1;
      atomic_fetch_add_explicit(&out[(c0 + c_off) * p.width],
                                fma(Ah - a0, M0, fma(Bh - eB0, M1, (a3 - eC0) * M2)),
                                memory_order_relaxed);
      if ((flags & kFastRootBlock) == 0u) {
        const float a1 = eB0 + Ah, a2 = eC0 + Bh;
        #pragma unroll
        for (uint k = 0; k < Q; ++k) {
          const float4 b3 = qc.b3[k];
          S[r][k] = P[r][k] * fma(b3.x, a0, fma(b3.y, a1, fma(b3.z, a2, b3.w * a3)));
        }
      }
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void quad_trees_hyb(
    device const ushort2* keys2   [[buffer(0)]],
    device const uint4* stream    [[buffer(1)]],
    device const float* tables    [[buffer(2)]],
    device const uint* pieces     [[buffer(3)]],
    device atomic_float* sums     [[buffer(4)]],
    constant FastTreeParams& p    [[buffer(5)]],
    constant FastTreeQConst& qc   [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgs  [[simdgroups_per_threadgroup]]) {
  const uint group = tgid * sgs + sg;
  if (kFastR == 4u) {
    if (kFastQ == 1u)      FastHybridOH3B3Impl<1, 4>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else                   FastHybridOH3B3Impl<2, 4>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
  } else if (kFastR == 2u) {
    if (kFastQ == 1u)      FastHybridOH3B3Impl<1, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 2u) FastHybridOH3B3Impl<2, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 3u) FastHybridOH3B3Impl<3, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 4u) FastHybridOH3B3Impl<4, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 5u) FastHybridOH3B3Impl<5, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else                   FastHybridOH3B3Impl<6, 2>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
  } else {
    if (kFastQ == 1u)       FastHybridOH3B3Impl<1, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 2u)  FastHybridOH3B3Impl<2, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 3u)  FastHybridOH3B3Impl<3, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 4u)  FastHybridOH3B3Impl<4, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 5u)  FastHybridOH3B3Impl<5, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 6u)  FastHybridOH3B3Impl<6, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 7u)  FastHybridOH3B3Impl<7, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 8u)  FastHybridOH3B3Impl<8, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 9u)  FastHybridOH3B3Impl<9, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 10u) FastHybridOH3B3Impl<10, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 11u) FastHybridOH3B3Impl<11, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else if (kFastQ == 12u) FastHybridOH3B3Impl<12, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
    else                    FastHybridOH3B3Impl<16, 1>(keys2, stream, tables, pieces, sums, p, qc, group, lane);
  }
}
