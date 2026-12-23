// Runs compiled tree programs through an interpreter that mirrors the Metal kernel and
// compares the results with the fp64 reference implementation.
//
//   g++ -std=c++20 -O2 -o test_tree_program tests/test_tree_program.cpp
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../include/metal_treeshap/preprocess.h"
#include "../include/metal_treeshap/tree_program.h"
#include "../reference/reference_shap.h"
#include "random_paths.h"

using namespace metal_treeshap;
using testing::ForestOptions;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return 1;                                                            \
    }                                                                      \
  } while (0)

// One row of the kernel in shaders/treeshap.metal. Every access is bounds-checked.
static std::vector<double> Interpret(const tree_program::Program& program, const float* row) {
  using namespace tree_program;
  std::vector<double> sums(program.num_cells);
  auto word = [&](size_t record, size_t i) { return program.stream.at(4 * record + i); };
  auto state = [&](size_t record, uint32_t stride) {
    const int32_t key = FeatureKey(row[program.features.at(word(record, 3))]);
    if (key == kMissingKey) return word(record + 1, 0) & 0xFFFF;
    const uint32_t offset = static_cast<uint32_t>(key) - word(record, 0);
    return offset < word(record, 1) ? 0 : offset < word(record, 2) ? stride : 2 * stride;
  };
  for (const Batch& batch : program.batches) {
    const unsigned Q = batch.order;
    for (uint32_t piece = 0; piece < batch.num_pieces; ++piece) {
      size_t next = program.pieces.at(batch.first_piece + piece);
      std::vector<std::vector<double>> stack(1, std::vector<double>(Q));
      std::vector<double> P(Q), S(Q);
      std::vector<uint32_t> states;
      for (;;) {
        const uint32_t header = word(next++, 0);
        for (uint32_t n = header & 0xFF; n != 0; --n, ++next) {
          double phi = 0.0;
          for (unsigned k = 0; k < Q; ++k) {
            const float* c = &program.tables.at(word(next, 0) + states.back() * 2 * Q + k);
            phi += S[k] * c[0] + stack.back()[k] * c[Q];
            S[k] += stack.back()[k];
          }
          sums.at(word(next, 1)) += phi;
          states.pop_back();
          stack.pop_back();
        }
        if (header & kEndOfPiece) {
          if (!states.empty()) throw std::logic_error("unfinished splits");
          break;
        }
        for (unsigned k = 0; k < Q; ++k) {
          P[k] = header & kFreshTree ? batch.weights[k] : stack.back()[k];
          stack.back()[k] = S[k];
        }
        for (uint32_t n = header >> 8 & 0xFF; n != 0; --n, next += 2) {
          states.push_back(state(next, 1));
          stack.emplace_back(Q);
          if (states.size() > kMaxStack) throw std::logic_error("stack overflow");
          for (unsigned k = 0; k < Q; ++k) {
            const size_t entry = word(next + 1, 1) + states.back() * 2 * Q + k;
            stack.back()[k] = P[k] * program.tables.at(entry + Q);
            P[k] *= program.tables.at(entry);
          }
        }
        size_t entry = word(next + 1, 1);
        for (unsigned i = 0; i < kBlockSplits; ++i) {
          entry += state(next + 2 * i, word(next + 2 * i + 1, 0) >> 16);
        }
        for (unsigned k = 0; k < Q; ++k) S[k] = P[k] * program.tables.at(entry + k);
        for (unsigned i = 0; i < kBlockSplits; ++i, next += 2) {
          for (unsigned k = 0; k < Q; ++k) {
            sums.at(word(next + 1, 2)) += P[k] * program.tables.at(entry + (i + 1) * Q + k);
          }
        }
      }
    }
  }
  std::vector<double> phis(program.cells.size());
  for (size_t i = 0; i < phis.size(); ++i) {
    if (program.cells[i] >= 0) phis[i] = sums.at(static_cast<size_t>(program.cells[i]));
  }
  return phis;
}

// Largest deviation from the reference over random rows, or infinity without a program.
static double MaxError(std::mt19937& rng, const std::vector<PathElement>& paths,
                       const ForestOptions& options) {
  const auto features = static_cast<size_t>(options.features);
  const auto groups = static_cast<size_t>(options.groups);
  const auto program = tree_program::Compile(paths, groups, features, SIZE_MAX);
  if (!program) return std::numeric_limits<double>::infinity();
  constexpr size_t rows = 40;
  const auto X = testing::RandomRows(rng, paths, rows, features);
  const Preprocessed pp = Preprocess(paths, groups, features);
  const size_t stride = groups * (features + 1);
  std::vector<double> expected(rows * stride);
  ShapReference(DenseDataset{X.data(), rows, features}, pp, groups, expected.data(),
                std::vector<double>(groups));
  double error = 0.0;
  for (size_t row = 0; row < rows; ++row) {
    const auto actual = Interpret(*program, &X[row * features]);
    for (size_t i = 0; i < stride; ++i) {
      if (i % (features + 1) == features) continue;  // the host adds the bias
      error = std::max(error, std::fabs(actual[i] - expected[row * stride + i]));
    }
  }
  return error;
}

static std::vector<PathElement> Reorder(const std::vector<PathElement>& paths,
                                        const std::vector<uint64_t>& ids) {
  std::vector<PathElement> result = paths;
  for (auto& e : result) e.path_idx = ids[e.path_idx];
  return result;
}

static int TestKeys() {
  using tree_program::FeatureKey;
  constexpr float inf = std::numeric_limits<float>::infinity();
  const float values[] = {-inf, -std::numeric_limits<float>::max(), -1.0f, -1e-45f, 0.0f,
                          1e-45f, 1.0f, std::nextafter(1.0f, 2.0f), inf};
  for (float a : values) {
    CHECK(FeatureKey(a) > tree_program::kMissingKey);
    for (float b : values) CHECK((a < b) == (FeatureKey(a) < FeatureKey(b)));
  }
  CHECK(FeatureKey(-0.0f) == FeatureKey(0.0f));
  CHECK(FeatureKey(std::nanf("")) == tree_program::kMissingKey);
  CHECK(FeatureKey(-std::nanf("")) == tree_program::kMissingKey);

  // Compact bins must preserve all split comparisons, including threshold
  // equality, signed zero, infinities and the dedicated missing bin.
  std::vector<int32_t> cuts;
  for (float x : values) cuts.push_back(FeatureKey(x));
  auto bin = [&](float x) {
    return fast_tree_program::QuantizeFeature(x, cuts.data(), static_cast<uint32_t>(cuts.size()));
  };
  CHECK(bin(std::nanf("")) == 0 && bin(-std::nanf("")) == 0);
  CHECK(bin(-0.0f) == bin(0.0f));
  for (float x : values) {
    for (size_t j = 0; j < cuts.size(); ++j) CHECK((bin(x) <= j + 1) == (x < values[j]));
  }
  return 0;
}

static int TestRules() {
  for (unsigned q : tree_program::kOrders) {
    const auto rule = tree_program::GaussLegendre(q);
    for (unsigned degree = 0; degree < 2 * q; ++degree) {
      double sum = 0.0;
      for (unsigned k = 0; k < q; ++k) sum += rule.w[k] * std::pow(rule.t[k], degree);
      CHECK(std::fabs(sum - 1.0 / (degree + 1)) < 1e-14);
    }
  }
  // The compact compiler folds the t=0 node into the initial sums. A rule
  // with q remaining nodes must reproduce every moment through degree 2q.
  for (unsigned q = 0; q <= fast_tree_program::kMaxFastOrder; ++q) {
    const auto rule = fast_tree_program::GaussRadau(q);
    CHECK(rule.t.size() == q && rule.w.size() == q);
    for (unsigned degree = 0; degree <= 2 * q; ++degree) {
      double sum = degree == 0 ? rule.w0 : 0.0;
      for (unsigned k = 0; k < q; ++k) sum += rule.w[k] * std::pow(rule.t[k], degree);
      CHECK(std::fabs(sum - 1.0 / (degree + 1)) < 1e-13);
    }
  }
  return 0;
}

static int TestRandomForests() {
  std::mt19937 rng(20260712);
  double worst = 0.0;
  bool order_used[17] = {};
  for (int trial = 0; trial < 240; ++trial) {
    ForestOptions options;
    options.trees = 1 + trial % 7;
    options.max_depth = trial % 3 == 0 ? 12 + trial % 20 : 1 + trial % 9;
    options.features = trial % 4 == 0 ? 2 + trial % 3 : 40;  // few features repeat a lot
    options.groups = 1 + trial % 3;
    options.leaf_chance = options.max_depth > 9 ? 0.45 : 0.15;
    options.dropped_leaves = trial % 5 == 0 ? 0.4 : 0.0;
    auto paths = testing::RandomPaths(rng, options);
    if (paths.empty() || paths.size() == 1) continue;
    if (trial % 6 == 1) {  // neighbors come from unrelated trees
      std::vector<uint64_t> ids(paths.back().path_idx + 1);
      std::iota(ids.begin(), ids.end(), 0);
      std::shuffle(ids.begin(), ids.end(), rng);
      paths = Reorder(paths, ids);
    }
    const auto program = tree_program::Compile(paths, options.groups, options.features, SIZE_MAX);
    if (!program) {  // only dropped leaves can remove all splits
      CHECK(options.dropped_leaves > 0.0);
      continue;
    }
    for (const auto& batch : program->batches) order_used[batch.order] = true;
    const double error = MaxError(rng, paths, options);
    CHECK(error < 1e-5);
    worst = std::max(worst, error);
  }
  for (unsigned order : {1u, 2u, 3u, 4u, 6u, 8u}) CHECK(order_used[order]);
  std::printf("random forests ok, max error %.2e\n", worst);
  return 0;
}

// A chain of splits, each with one leaf and the rest of the chain. Also reaches the
// highest orders.
static std::vector<PathElement> Chain(int depth, int features) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<PathElement> paths, prefix;
  for (int leaf = 0; leaf <= depth; ++leaf) {
    std::vector<PathElement> path{PathElement{}};
    path.insert(path.end(), prefix.begin(), prefix.end());
    PathElement split;
    split.feature_idx = leaf % features;
    const auto cut = static_cast<float>(leaf / features) - 3.0f;
    if (leaf < depth) {
      split.split_condition = {-inf, cut, leaf % 3 == 0};
      split.zero_fraction = 0.25;
      path.push_back(split);
      split.split_condition = {cut, inf, leaf % 3 != 0};
      split.zero_fraction = 0.75;
      prefix.push_back(split);
    }
    for (auto& e : path) {
      e.path_idx = static_cast<uint64_t>(leaf);
      e.v = 1.0f / static_cast<float>(leaf + 1);
      paths.push_back(e);
    }
  }
  return paths;
}

static int TestLimits() {
  std::mt19937 rng(7);
  ForestOptions options;
  for (int depth = 1; depth <= 31; ++depth) {
    options.features = depth;
    const auto program = tree_program::Compile(Chain(depth, depth), 1, depth, SIZE_MAX);
    CHECK(program && program->batches.size() == 1);
    CHECK(program->num_splits == static_cast<size_t>(depth));  // all prefixes are shared
    CHECK(program->batches[0].order >= static_cast<unsigned>(depth + 1) / 2);
    CHECK(MaxError(rng, Chain(depth, depth), options) < 1e-5);
  }
  // The path length after merging repeated features is what counts for the other kernels.
  // The stack must hold the unmerged splits above the last block.
  options.features = 5;
  CHECK(MaxError(rng, Chain(35, 5), options) < 1e-5);
  CHECK(!tree_program::Compile(Chain(36, 5), 1, 5, SIZE_MAX));

  // Large trees are cut into pieces that repeat only a small part.
  options = {.trees = 1, .max_depth = 11, .features = 30, .leaf_chance = 0.0};
  const auto large = testing::RandomPaths(rng, options);
  const auto program = tree_program::Compile(large, 1, 30, SIZE_MAX);
  const size_t splits = large.back().path_idx;  // one less than the number of leaves
  CHECK(splits > 1500 && program && program->pieces.size() >= splits / 96);
  CHECK(program->num_splits >= splits && program->num_splits < splits + splits / 8);
  CHECK(MaxError(rng, large, options) < 1e-5);

  // Nothing to run, nothing to share, or no room for the accumulator map.
  CHECK(!tree_program::Compile({}, 1, 1, SIZE_MAX));
  CHECK(!tree_program::Compile({PathElement{}}, 1, 1, SIZE_MAX));
  CHECK(!tree_program::Compile(Chain(3, 3), 1, 3, 2));
  CHECK(!tree_program::Compile(Chain(3, 3), 1 << 20, 1 << 20, SIZE_MAX));
  auto huge = Chain(3, 3);
  for (auto& e : huge) e.v = 3e38f;  // would overflow in fp32 sums
  CHECK(!tree_program::Compile(huge, 1, 3, SIZE_MAX));
  return 0;
}

// An element with two finite bounds stands for two consecutive splits.
static int TestMergedIntervals() {
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<PathElement> paths;
  int id = 0;
  for (auto [lower, upper, missing, z] : {std::tuple{-inf, -1.0f, false, 0.25},
                                          std::tuple{-1.0f, 1.0f, true, 0.5},
                                          std::tuple{1.0f, inf, false, 0.25}}) {
    for (int side = 0; side < 2; ++side, ++id) {
      PathElement e;
      e.path_idx = static_cast<uint64_t>(id);
      e.v = static_cast<float>(id * id) - 3.0f;
      paths.push_back(e);
      e.feature_idx = 0;
      e.split_condition = {lower, upper, missing};
      e.zero_fraction = z;
      paths.push_back(e);
      e.feature_idx = 1;
      e.split_condition = {side ? 0.0f : -inf, side ? inf : 0.0f, side == 0};
      e.zero_fraction = side ? 0.125 : 0.875;
      paths.push_back(e);
      // A condition that every value satisfies still has a cover.
      e.feature_idx = 2;
      e.split_condition = {-inf, inf, side == 1};
      e.zero_fraction = 0.5;
      paths.push_back(e);
    }
  }
  std::mt19937 rng(3);
  ForestOptions options;
  options.features = 3;
  CHECK(MaxError(rng, paths, options) < 1e-5);
  return 0;
}

int main() {
  if (TestKeys() || TestRules() || TestRandomForests() || TestLimits() || TestMergedIntervals()) {
    return 1;
  }
  std::printf("ALL TREE PROGRAM TESTS PASSED\n");
  return 0;
}
