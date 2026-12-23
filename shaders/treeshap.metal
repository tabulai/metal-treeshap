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
