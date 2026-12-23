// Random tree ensembles as root-to-leaf paths, shared by the tree-program tests.
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <vector>

#include "../include/metal_treeshap/paths.h"

namespace metal_treeshap::testing {

struct ForestOptions {
  int trees = 8;
  int max_depth = 6;
  int features = 8;
  int groups = 1;
  double leaf_chance = 0.15;     // of stopping above max_depth
  double dropped_leaves = 0.0;   // leaves an incomplete tree
};

inline std::vector<PathElement> RandomPaths(std::mt19937& rng, const ForestOptions& options) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::vector<PathElement> paths, prefix;
  uint64_t next_path = 0;

  auto grow = [&](auto&& self, int group, int depth) -> void {
    // Thresholds lie strictly inside what the path leaves open, as in a trained tree.
    PathElement split;
    split.group = group;
    bool leaf = depth == options.max_depth || (depth > 0 && unit(rng) < options.leaf_chance);
    float lower = 0.0f, upper = 0.0f;
    for (int attempt = 0; !leaf; ++attempt) {
      split.feature_idx = static_cast<int64_t>(unit(rng) * options.features);
      XgboostSplitCondition open;
      for (const auto& e : prefix) {
        if (e.feature_idx == split.feature_idx) open.Merge(e.split_condition);
      }
      lower = std::max(open.feature_lower_bound, -4.0f);
      upper = std::min(open.feature_upper_bound, 4.0f);
      if (upper - lower > 1e-3f) break;
      leaf = attempt == 8;
    }
    if (leaf) {
      const auto value = static_cast<float>(2.0 * unit(rng) - 1.0);
      if (unit(rng) < options.dropped_leaves) return;
      PathElement root;
      root.group = group;
      std::vector<PathElement> path{root};
      path.insert(path.end(), prefix.begin(), prefix.end());
      for (auto& e : path) {
        e.path_idx = next_path;
        e.v = value;
        paths.push_back(e);
      }
      ++next_path;
      return;
    }
    // Zero is a common threshold, and its sign must not matter.
    float cut = lower + (upper - lower) * static_cast<float>(0.1 + 0.8 * unit(rng));
    if (lower < 0.0f && upper > 0.0f && unit(rng) < 0.3) cut = unit(rng) < 0.5 ? 0.0f : -0.0f;
    const bool missing_left = unit(rng) < 0.5;
    const double kind = unit(rng);
    const double cover = kind < 0.05 ? 0.0 : kind < 0.1 ? 1e-6 : 0.02 + 0.96 * unit(rng);
    for (bool left : {true, false}) {
      split.split_condition = {left ? -inf : cut, left ? cut : inf, missing_left == left};
      split.zero_fraction = left ? cover : 1.0 - cover;
      prefix.push_back(split);
      self(self, group, depth + 1);
      prefix.pop_back();
    }
  };
  for (int tree = 0; tree < options.trees; ++tree) grow(grow, tree % options.groups, 0);
  return paths;
}

// Rows that mix ordinary values with missing values, infinities, both zeros and values
// that equal a threshold.
inline std::vector<float> RandomRows(std::mt19937& rng, const std::vector<PathElement>& paths,
                                     size_t rows, size_t features) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  const float special[] = {std::numeric_limits<float>::quiet_NaN(), inf, -inf, 0.0f, -0.0f};
  std::vector<std::vector<float>> cuts(features);
  for (const auto& e : paths) {
    if (e.IsRoot()) continue;
    const auto& split = e.split_condition;
    const float cut = split.feature_upper_bound < inf ? split.feature_upper_bound
                                                      : split.feature_lower_bound;
    cuts[static_cast<size_t>(e.feature_idx)].push_back(cut);
  }
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::vector<float> X(rows * features);
  for (size_t i = 0; i < X.size(); ++i) {
    const auto& own = cuts[i % features];
    const double kind = unit(rng);
    if (kind < 0.2) {
      X[i] = special[static_cast<size_t>(unit(rng) * std::size(special))];
    } else if (kind < 0.4 && !own.empty()) {
      X[i] = own[static_cast<size_t>(unit(rng) * own.size())];
    } else {
      X[i] = static_cast<float>(10.0 * unit(rng) - 5.0);
    }
  }
  return X;
}

}  // namespace metal_treeshap::testing
