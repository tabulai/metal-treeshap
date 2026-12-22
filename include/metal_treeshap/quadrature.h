// Bounded precomputation for the Metal atomic Quadrature-TreeSHAP kernel.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "paths.h"

namespace metal_treeshap::detail_quadrature {

inline constexpr unsigned kMaxCachedDepth = 13;
inline constexpr size_t kMaxCacheWords = (128u << 20) / sizeof(uint32_t);

// Gauss-Legendre on [0, 1], with the same order and indexing as treeshap.metal.
// Keep double precision until the final table store.
struct Node {
  double t, weight;
};
inline constexpr Node kRule[] = {
    {0.5000000000000000, 1.0000000000000000},
    {0.2113248654051871, 0.5000000000000000},
    {0.7886751345948129, 0.5000000000000000},
    {0.0694318442029737, 0.1739274225687269},
    {0.3300094782075719, 0.3260725774312731},
    {0.6699905217924281, 0.3260725774312731},
    {0.9305681557970263, 0.1739274225687269},
    {0.0198550717512319, 0.0506142681451881},
    {0.1016667612931866, 0.1111905172266872},
    {0.2372337950418355, 0.1568533229389436},
    {0.4082826787521751, 0.1813418916891810},
    {0.5917173212478249, 0.1813418916891810},
    {0.7627662049581645, 0.1568533229389436},
    {0.8983332387068134, 0.1111905172266872},
    {0.9801449282487681, 0.0506142681451881},
};
static_assert(2 * std::bit_ceil((kMaxCachedDepth + 1) / 2) - 1 <= std::size(kRule));

// For every proper subset S of passing features, tabulate the integral of
// product_j ((1-t) z_j + t [j in S]) / (1-t). The excluded feature i is
// always absent, so its factor cancels the denominator and leaves z_i.
// Multiplying the lookup by (o_i-z_i)/z_i gives the desired integral for i.
// All lanes share this one table. The all-ones entry is never accessed.
inline void FillTable(const GpuPathElement* features, unsigned depth, uint32_t* words,
                      double* scratch) {
  const unsigned order = std::bit_ceil((depth + 1) / 2);
  const unsigned count = 1u << depth;
  double* sum = scratch;
  double* product = scratch + count;
  std::fill_n(sum, count, 0.0);
  for (unsigned k = 0; k < order; ++k) {
    const auto [t, weight] = kRule[order - 1 + k];
    product[0] = weight / (1.0 - t);
    for (unsigned f = 0; f < depth; ++f) {
      const double miss = (1.0 - t) * features[f].zero_fraction;
      const unsigned bit = 1u << f;
      for (unsigned m = 0; m < bit; ++m) {
        product[m + bit] = product[m] * (miss + t);
        product[m] *= miss;
      }
    }
    for (unsigned m = 0; m < count; ++m) sum[m] += product[m];
  }
  for (unsigned m = 0; m + 1 < count; ++m) {
    words[m] = std::bit_cast<uint32_t>(static_cast<float>(sum[m]));
  }
}

// The segment buffer starts with the unchanged bin boundaries. Append only
// complete tables and put their absolute word offsets in the otherwise unused
// missing-branch flag of each root. Ordinary flags 0 and 1 select direct
// integration, including when an older host loads the new shader.
inline size_t PlanTables(std::vector<GpuPathElement>& packed, size_t segment_words,
                         size_t max_buffer_words) {
  const size_t limit = std::min<size_t>(max_buffer_words, UINT32_MAX);
  if (segment_words >= limit) return segment_words;
  size_t available = std::min(kMaxCacheWords, limit - segment_words);
  size_t words = segment_words;
  // Best-fit decreasing puts the longest paths first. Walk backwards so a
  // limited cache tends to serve more paths. Allocate the final size once.
  for (size_t end = packed.size(); end && available;) {
    size_t root = end - 1;
    while (packed[root].feature_idx >= 0) --root;
    const auto depth = static_cast<unsigned>(end - root - 1);
    end = root;
    if (!depth || depth > kMaxCachedDepth) continue;
    const unsigned count = (1u << depth) - 1;
    if (count > available) continue;
    double z = 1.0;
    for (unsigned i = 1; i <= depth; ++i) z *= packed[root + i].zero_fraction;
    // Keep cached products normal in fp32 and the GPU's hit multiplier finite
    // even if fast math reassociates it with the leaf value. Zero covers take
    // the division-free miss formula in the direct kernel.
    if (z <= 1e-26 || std::abs(packed[root].v) > z * std::numeric_limits<float>::max() / 2) {
      continue;
    }
    packed[root].is_missing_branch = static_cast<uint32_t>(words);
    words += count;
    available -= count;
  }
  return words;
}

// The range starts and ends at bin boundaries, hence also at path boundaries.
inline void FillTables(std::vector<GpuPathElement>& packed, size_t begin, size_t limit,
                       uint32_t* words) {
  // One reusable allocation per block. No exception can escape a dispatch worker.
  std::unique_ptr<double[]> scratch(new (std::nothrow) double[2u << kMaxCachedDepth]);
  for (size_t root = begin; root < limit;) {
    size_t end = root + 1;
    while (end < limit && packed[end].feature_idx >= 0) ++end;
    const uint32_t offset = packed[root].is_missing_branch;
    if (offset > 1) {
      if (scratch) {
        FillTable(&packed[root + 1], static_cast<unsigned>(end - root - 1), words + offset,
                  scratch.get());
      } else {
        packed[root].is_missing_branch = 0;  // use direct integration
      }
    }
    root = end;
  }
}

}  // namespace metal_treeshap::detail_quadrature
