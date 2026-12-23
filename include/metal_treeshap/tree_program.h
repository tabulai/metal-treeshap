// Compiles root-to-leaf paths into the instruction stream of the fused
// Quadrature-TreeSHAP kernel (`quadrature_trees` in shaders/treeshap.metal).
//
// A path with d features needs d output updates, so a tree with L leaves needs about
// L * depth of them. Sharing the common prefixes again leaves one per split. For a split
// n on a feature j let z and o be the cover product and the hit indicator over all splits
// on j down to a given point of the path, and f(t) = (1-t) z + t o. A single depth-first
// pass evaluates, at every Gauss-Legendre node t_k,
//
//   P(t_k)  product of f over the features on the way down (times the node's weight),
//   S(t_k)  sum of leaf value * P over the leaves below, on the way back up,
//
// and the split adds sum_k [c_left(t_k) S_left(t_k) + c_right(t_k) S_right(t_k)] to the
// contribution of j. The coefficients c hold the change of (o - z) / f across the split,
// which accounts for repeated features. They depend only on the model and on which of
// three states the row is in: it goes left, it goes right, or an earlier split on j
// already sent it elsewhere. The host tabulates them in fp64, one row per state, so the
// kernel contains no division and never sees a zero cover.
//
// Subtrees of up to kBlockSplits splits become one table indexed by their joint state.
//
// This header is pure C++20 and is tested on any platform (tests/test_tree_program.cpp).
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "paths.h"

namespace metal_treeshap::tree_program {

// Shared with shaders/treeshap.metal.
inline constexpr unsigned kRowBlock = 32;     // rows per block of the transposed buffers
inline constexpr unsigned kBlockSplits = 3;   // splits folded into one table
inline constexpr unsigned kMaxStack = 32;     // splits above a block on any path
inline constexpr uint32_t kFreshTree = 1u << 16;
inline constexpr uint32_t kEndOfPiece = 1u << 17;
inline constexpr int32_t kMissingKey = std::numeric_limits<int32_t>::min();

// A piece is the work of one SIMD-group on one block of rows and runs serially. Trees are
// cut into pieces of about kPieceSplits: smaller ones give short batches more parallelism,
// larger ones repeat fewer prefixes. Only tiny trees share a piece.
inline constexpr size_t kPieceSplits = 96;
inline constexpr size_t kSharedPieceSplits = 8;
inline constexpr unsigned kOrders[] = {1, 2, 3, 4, 6, 8, 12, 16};

// Maps floats to integers so that x < y iff Key(x) < Key(y), with -0 equal to +0. Both
// infinities behave like ordinary values. NaN must be replaced by kMissingKey.
inline int32_t Key(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  return std::bit_cast<int32_t>(bits >> 31 ? 0x80000000u - bits : bits);
}
inline int32_t FeatureKey(float x) { return std::isnan(x) ? kMissingKey : Key(x); }

// All pieces that use one quadrature rule. They share a pipeline and a dispatch.
struct Batch {
  unsigned order = 0;
  uint32_t first_piece = 0;
  uint32_t num_pieces = 0;
  float weights[16] = {};  // initial P at each node
};

// The stream consists of four-word records. Each group of records in a piece holds
//   {finished | entered << 8 | flags, 0, 0, 0}
//   finished x {table, cell, 0, 0}         splits whose subtrees are complete
//   entered  x Split                       splits on the way down to the next block
//   kBlockSplits x Split                   the block (unless kEndOfPiece is set)
// where Split takes two records:
//   {lo, cut - lo, hi - lo, column}, {missing | stride << 16, table, cell, 0}
// The interval [lo, hi) in key space is what earlier splits on the feature allow. The
// state is 0 below the cut, 1 up to hi and 2 outside. A block's table row is the sum of
// state * stride over its splits. Entered splits have stride 1 and pick one of up to three
// table rows. `missing` is the scaled state of a missing value.
struct Program {
  std::vector<uint32_t> stream;
  std::vector<float> tables;
  std::vector<uint32_t> pieces;    // first record of each piece
  std::vector<uint32_t> features;  // dataset column of each key column
  std::vector<int32_t> cells;      // accumulator of each output cell, or -1
  std::vector<Batch> batches;
  uint32_t num_cells = 0;
  size_t num_splits = 0;
};

// Nodes and weights of the Q-point Gauss-Legendre rule on [0, 1].
struct Rule {
  std::vector<double> t, w;
};
inline Rule GaussLegendre(unsigned q) {
  Rule rule;
  for (unsigned i = 0; i < q; ++i) {
    // Newton's method on the Legendre polynomial from the usual asymptotic guess.
    double x = std::cos(std::numbers::pi * (i + 0.75) / (q + 0.5)), slope = 1.0;
    for (int step = 0; step < 100; ++step) {
      double before = 1.0, value = x;
      for (unsigned n = 2; n <= q; ++n) {
        const double next = ((2.0 * n - 1.0) * x * value - (n - 1.0) * before) / n;
        before = value;
        value = next;
      }
      slope = q * (x * value - before) / (x * x - 1.0);
      const double delta = value / slope;
      x -= delta;
      if (std::fabs(delta) < 1e-15) break;
    }
    rule.t.push_back(0.5 * (1.0 - x));
    rule.w.push_back(1.0 / ((1.0 - x * x) * slope * slope));
  }
  return rule;
}

struct Node {
  static constexpr int32_t kLeaf = -1, kAbsent = -2;  // an absent child contributes zero
  int32_t feature;
  int32_t cut;  // left iff Key(x) < cut
  bool default_left;
  double z[2];
  int32_t child[2] = {kAbsent, kAbsent};
  float leaf[2] = {0.0f, 0.0f};
};
struct Tree {
  int32_t root;
  int32_t group;
  size_t splits = 0;
};
struct Forest {
  std::vector<Node> nodes;
  std::vector<Tree> trees;
};

// Rebuilds binary trees from paths whose elements run from the root to the leaf, by
// attaching each path to the previous one where they first diverge. The extractor emits
// leaves depth first, which recovers the original trees. Any other input is still
// correct: contributions add over an arbitrary partition of the paths, and a path that
// does not fit simply starts a new tree. The same property lets large trees be cut into
// pieces that repeat only their common prefix.
inline Forest FusePaths(const std::vector<PathElement>& paths) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  struct Edge {
    int32_t feature, cut;
    int side;
    bool default_left;
    double z;
  };
  Forest forest;
  std::vector<Edge> edges;
  std::vector<std::pair<int32_t, int>> spine;  // (node, side) along the previous path
  for (size_t begin = 0, end; begin < paths.size(); begin = end) {
    edges.clear();
    for (end = begin; end < paths.size() && paths[end].path_idx == paths[begin].path_idx; ++end) {
      const PathElement& e = paths[end];
      if (e.IsRoot()) continue;
      const auto& split = e.split_condition;
      const auto feature = static_cast<int32_t>(e.feature_idx);
      const float lower = split.feature_lower_bound, upper = split.feature_upper_bound;
      const bool missing = split.is_missing_branch, bounded = upper != inf;
      // An interval with two finite ends is a pair of consecutive splits.
      if (bounded) edges.push_back({feature, Key(upper), 0, missing, e.zero_fraction});
      if (!bounded || lower != -inf) {
        edges.push_back({feature, Key(lower), 1, !missing, bounded ? 1.0 : e.zero_fraction});
      }
    }
    if (edges.empty()) continue;  // a stump affects only the bias

    // Find the first split that the previous path left through its other side.
    const int32_t group = paths[begin].group;
    size_t depth = 0;
    bool attach = false;
    if (!forest.trees.empty() && forest.trees.back().group == group) {
      for (; depth < std::min(edges.size(), spine.size()); ++depth) {
        const Node& n = forest.nodes[spine[depth].first];
        const Edge& e = edges[depth];
        if (n.feature != e.feature || n.cut != e.cut || n.default_left != e.default_left) break;
        if (e.side != spine[depth].second) {
          attach = n.child[e.side] == Node::kAbsent;
          break;
        }
        if (n.z[e.side] != e.z) break;
      }
      // Prefer cuts near the root, where a new piece repeats little.
      const size_t splits = forest.trees.back().splits;
      if (splits >= kPieceSplits || (depth < 2 && splits >= kPieceSplits / 2)) attach = false;
    }
    if (!attach) {
      forest.trees.push_back({static_cast<int32_t>(forest.nodes.size()), group});
      spine.clear();
      depth = 0;
    } else {
      spine.resize(depth + 1);
      spine[depth].second = edges[depth].side;
    }
    for (size_t i = depth; i < edges.size(); ++i) {
      const Edge& e = edges[i];
      if (i == spine.size()) {
        const auto id = static_cast<int32_t>(forest.nodes.size());
        if (i > depth) forest.nodes[spine[i - 1].first].child[spine[i - 1].second] = id;
        forest.nodes.push_back({e.feature, e.cut, e.default_left, {1.0 - e.z, 1.0 - e.z}});
        ++forest.trees.back().splits;
        spine.push_back({id, e.side});
      }
      forest.nodes[spine[i].first].z[e.side] = e.z;
    }
    Node& last = forest.nodes[spine.back().first];
    last.child[edges.back().side] = Node::kLeaf;
    last.leaf[edges.back().side] = paths[begin].v;
  }
  return forest;
}

class Compiler {
 public:
  Compiler(const Forest& forest, size_t num_groups, size_t num_cols)
      : forest_(forest), stride_(num_cols + 1), column_(num_cols, -1), size_(forest.nodes.size()) {
    program_.cells.assign(num_groups * stride_, -1);
  }

  // Returns nothing if the forest does not fit the format. Callers then integrate each
  // path separately.
  std::optional<Program> Run() {
    std::map<unsigned, std::vector<const Tree*>> by_order;
    std::vector<int32_t> seen;
    for (const Tree& tree : forest_.trees) {
      const unsigned points = (MaxFeatures(tree.root, seen) + 1) / 2;
      const auto order = std::lower_bound(std::begin(kOrders), std::end(kOrders), points);
      if (order == std::end(kOrders)) return std::nullopt;
      by_order[*order].push_back(&tree);
      program_.num_splits += tree.splits;
    }
    for (const auto& [order, trees] : by_order) {
      rule_ = GaussLegendre(order);
      Batch batch{order, static_cast<uint32_t>(program_.pieces.size()), 0, {}};
      for (unsigned k = 0; k < order; ++k) {
        batch.weights[k] = static_cast<float>(rule_.w[k] / (1.0 - rule_.t[k]));
      }
      size_t splits = 0;
      for (const Tree* tree : trees) {
        if (splits == 0 || splits + tree->splits > kSharedPieceSplits) {
          if (splits) EndGroup(kEndOfPiece);
          program_.pieces.push_back(static_cast<uint32_t>(program_.stream.size() / 4));
          splits = 0;
        }
        group_ = static_cast<size_t>(tree->group);
        flags_ = kFreshTree;
        Visit(tree->root);
        splits += tree->splits;
      }
      EndGroup(kEndOfPiece);
      batch.num_pieces = static_cast<uint32_t>(program_.pieces.size()) - batch.first_piece;
      program_.batches.push_back(batch);
    }
    constexpr size_t limit = std::numeric_limits<uint32_t>::max();
    if (!valid_ || program_.stream.size() / 4 > limit || program_.tables.size() > limit) {
      return std::nullopt;
    }
    return std::move(program_);
  }

 private:
  // What the earlier splits on a feature leave open, and their cover product.
  struct Prior {
    int32_t lo = kMissingKey, hi = std::numeric_limits<int32_t>::max();
    bool missing = true;
    double z = 1.0;
    bool Open() const { return *this == Prior{}; }
    bool operator==(const Prior&) const = default;
  };
  struct Member {  // a split inside a block
    const Node* node;
    Prior prior;
    unsigned stride = 0;
    int child[2] = {-1, -1};
    unsigned States() const { return prior.Open() ? 2 : 3; }
  };

  unsigned MaxFeatures(int32_t id, std::vector<int32_t>& seen) const {
    const Node& n = forest_.nodes[id];
    const bool fresh = std::find(seen.begin(), seen.end(), n.feature) == seen.end();
    if (fresh) seen.push_back(n.feature);
    size_t most = 0;
    for (int32_t child : n.child) {
      if (child >= 0) most = std::max<size_t>(most, MaxFeatures(child, seen));
      if (child == Node::kLeaf) most = std::max(most, seen.size());
    }
    if (fresh) seen.pop_back();
    return static_cast<unsigned>(most);
  }

  size_t Size(int32_t id) {
    if (id < 0) return 0;
    if (!size_[id]) size_[id] = 1 + Size(forest_.nodes[id].child[0]) + Size(forest_.nodes[id].child[1]);
    return size_[id];
  }

  Prior Find(int32_t feature) const {
    for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
      if (it->first == feature) return it->second;
    }
    return {};
  }

  static Prior Follow(Prior p, const Node& n, int side) {
    (side ? p.lo : p.hi) = std::clamp(n.cut, p.lo, p.hi);
    p.missing = p.missing && n.default_left == (side == 0);
    p.z *= n.z[side];
    return p;
  }

  // The factor by which P changes from the split to its child, and the coefficient of the
  // child's S. P carries w/(1-t), which cancels the pole of the coefficient at t = 1.
  std::pair<double, double> Coefficients(const Prior& p, const Node& n, unsigned state, int side,
                                         unsigned k) const {
    const double t = rule_.t[k], s = 1.0 - t, z = p.z * n.z[side];
    if (state == 2) return {n.z[side], 0.0};
    const double before = s * p.z + t;
    if (static_cast<int>(state) != side) return {s * z / before, -1.0 / before};
    const double after = s * z + t;
    return {after / before, s * p.z * (1.0 - n.z[side]) / (after * before)};
  }

  void Store(double value) {
    // Leave room for the sums on the GPU.
    valid_ = valid_ && std::fabs(value) < 1e36;
    program_.tables.push_back(static_cast<float>(value));
  }

  uint32_t Cell(int32_t feature) {
    int32_t& cell = program_.cells[group_ * stride_ + static_cast<size_t>(feature)];
    if (cell < 0) cell = static_cast<int32_t>(program_.num_cells++);
    return static_cast<uint32_t>(cell);
  }

  void AppendSplit(std::vector<uint32_t>& out, const Prior& p, const Node& n, uint32_t stride,
                   size_t table) {
    int32_t& column = column_[static_cast<size_t>(n.feature)];
    if (column < 0) {
      column = static_cast<int32_t>(program_.features.size());
      program_.features.push_back(static_cast<uint32_t>(n.feature));
    }
    const auto lo = static_cast<uint32_t>(p.lo);
    const auto cut = static_cast<uint32_t>(std::clamp(n.cut, p.lo, p.hi));
    const uint32_t missing = p.missing ? (n.default_left ? 0 : 1) : 2;
    out.insert(out.end(), {lo, cut - lo, static_cast<uint32_t>(p.hi) - lo,
                           static_cast<uint32_t>(column), missing * stride | stride << 16,
                           static_cast<uint32_t>(table), Cell(n.feature), 0u});
  }

  void EndGroup(uint32_t flags) {
    const auto finished = static_cast<uint32_t>(finished_.size() / 4);
    const auto entered = static_cast<uint32_t>(entered_.size() / 8);
    auto& out = program_.stream;
    out.insert(out.end(), {finished | entered << 8 | flags, 0u, 0u, 0u});
    out.insert(out.end(), finished_.begin(), finished_.end());
    out.insert(out.end(), entered_.begin(), entered_.end());
    finished_.clear();
    entered_.clear();
    flags_ = 0;
  }

  void Visit(int32_t id) {
    if (Size(id) <= kBlockSplits) return VisitBlock(id);
    const Node& n = forest_.nodes[id];
    const Prior prior = Find(n.feature);
    // Descend into `first`. A leaf on the other side is folded into the table, so its S
    // is ready at once. Otherwise the stack holds P for `second`, then S of `first`.
    const int first = n.child[0] >= 0 ? 0 : 1, second = 1 - first;
    const bool both = n.child[second] >= 0;
    const unsigned states = prior.Open() ? 2 : 3;
    const auto order = static_cast<unsigned>(rule_.t.size());
    AppendSplit(entered_, prior, n, 1, program_.tables.size());
    for (unsigned state = 0; state < states; ++state) {
      for (int side : {first, second}) {
        const double leaf = side == first || both ? 1.0 : n.leaf[side];
        for (unsigned k = 0; k < order; ++k) {
          Store(Coefficients(prior, n, state, side, k).first * leaf);
        }
      }
    }
    const auto finish = static_cast<uint32_t>(program_.tables.size());
    for (unsigned state = 0; state < states; ++state) {
      // The kernel holds S of the child it visited last, then S from the stack.
      for (int side : {both ? second : first, both ? first : second}) {
        for (unsigned k = 0; k < order; ++k) Store(Coefficients(prior, n, state, side, k).second);
      }
    }
    valid_ = valid_ && ++stack_ <= kMaxStack;
    for (int side : {first, second}) {
      if (n.child[side] < 0) continue;
      path_.push_back({n.feature, Follow(prior, n, side)});
      Visit(n.child[side]);
      path_.pop_back();
    }
    --stack_;
    finished_.insert(finished_.end(), {finish, Cell(n.feature), 0u, 0u});
  }

  int Collect(int32_t id, std::vector<Member>& block) {
    const Node& n = forest_.nodes[id];
    const Prior prior = Find(n.feature);
    const auto index = static_cast<int>(block.size());
    block.push_back({&n, prior});
    for (int side : {0, 1}) {
      if (n.child[side] < 0) continue;
      path_.push_back({n.feature, Follow(prior, n, side)});
      const int child = Collect(n.child[side], block);
      block[index].child[side] = child;
      path_.pop_back();
    }
    return index;
  }

  // Returns S for P = `in` above the member and records its own contribution.
  double Evaluate(const std::vector<Member>& block, int index, const unsigned* state, unsigned k,
                  double in, double* phi) const {
    const Member& m = block[index];
    double total = 0.0;
    phi[index] = 0.0;
    for (int side : {0, 1}) {
      const auto [factor, c] = Coefficients(m.prior, *m.node, state[index], side, k);
      const double s = m.child[side] < 0
          ? in * factor * m.node->leaf[side]
          : Evaluate(block, m.child[side], state, k, in * factor, phi);
      total += s;
      phi[index] += c * s;
    }
    return total;
  }

  // One table row per joint state holds the multipliers of P for S and for the
  // contribution of each split. Blocks with fewer splits are padded with zeros.
  void VisitBlock(int32_t id) {
    std::vector<Member> block;
    Collect(id, block);
    unsigned rows = 1;
    for (auto m = block.rbegin(); m != block.rend(); ++m) {
      m->stride = rows;
      rows *= m->States();
    }
    EndGroup(flags_);
    const auto order = static_cast<unsigned>(rule_.t.size());
    const unsigned width = (1 + kBlockSplits) * order;
    const size_t table = program_.tables.size();
    for (unsigned i = 0; i < kBlockSplits; ++i) {
      const bool used = i < block.size();
      const Member& m = block[used ? i : 0];
      AppendSplit(program_.stream, m.prior, *m.node, used ? m.stride * width : 0, table);
    }
    std::vector<double> values(width);
    for (unsigned row = 0; row < rows; ++row) {
      unsigned state[kBlockSplits], rest = row;
      for (size_t i = 0; i < block.size(); ++i) {
        state[i] = rest / block[i].stride;
        rest %= block[i].stride;
      }
      std::fill(values.begin(), values.end(), 0.0);
      for (unsigned k = 0; k < order; ++k) {
        double phi[kBlockSplits];
        values[k] = Evaluate(block, 0, state, k, 1.0, phi);
        for (size_t i = 0; i < block.size(); ++i) values[(1 + i) * order + k] = phi[i];
      }
      for (double value : values) Store(value);
    }
  }

  const Forest& forest_;
  const size_t stride_;
  Program program_;
  Rule rule_;
  std::vector<int32_t> column_;
  std::vector<uint32_t> size_;
  std::vector<std::pair<int32_t, Prior>> path_;
  std::vector<uint32_t> finished_, entered_;  // records of the group being built
  size_t group_ = 0;
  uint32_t flags_ = 0;
  unsigned stack_ = 0;
  bool valid_ = true;
};

// `paths` must have passed Preprocess(). `path_elements` is the number of non-root
// elements after merging repeated features, i.e. the output updates of the per-path kernel.
inline std::optional<Program> Compile(const std::vector<PathElement>& paths, size_t num_groups,
                                      size_t num_cols, size_t path_elements) {
  // The accumulator map takes as much memory as one output row.
  constexpr size_t kMaxCells = size_t{1} << 28;
  if (num_cols >= kMaxCells || num_groups > kMaxCells / (num_cols + 1)) return std::nullopt;
  const auto by_path = [](const PathElement& a, const PathElement& b) {
    return a.path_idx < b.path_idx;
  };
  Forest forest;
  if (std::is_sorted(paths.begin(), paths.end(), by_path)) {
    forest = FusePaths(paths);
  } else {  // keep the order of the elements within each path
    std::vector<PathElement> sorted = paths;
    std::stable_sort(sorted.begin(), sorted.end(), by_path);
    forest = FusePaths(sorted);
  }
  // Paths without common prefixes gain nothing from the traversal.
  if (forest.trees.empty() || forest.nodes.size() > path_elements) return std::nullopt;
  return Compiler(forest, num_groups, num_cols).Run();
}

}  // namespace metal_treeshap::tree_program

// Fast fused Quadrature-TreeSHAP bytecode compiler.
//
// Extends tree_program with:
//   * 16-bit per-feature quantized cut bins (ushort2 keys, half the scratch bandwidth)
//   * Selective Left Gauss-Radau (t = 0 folded into a per-cell piecewise-constant table,
//     eliminating one quadrature node on odd-depth trees and dropping depth-3 trees to Q=1)
//   * Deep-tree Q-stratification and Open-Spine OpenH3 leaf blocks (zero table loads)
//   * Zero-table Open Enter, 1*Q Open Finish, H3-PAIR 7-split blocks with zero-table
//     open roots, compile-time cell dedup/folding, and compact B1/B2/B3 rows for Q >= 5
namespace metal_treeshap::fast_tree_program {

inline constexpr uint32_t kRootBlock     = 1u << 18;
inline constexpr uint32_t kIsPairBlk     = 1u << 19;
inline constexpr uint32_t kIsOpenPairBlk = 1u << 20;
inline constexpr uint32_t kB3NcShift     = 21u;
inline constexpr uint32_t kIsB3Blk       = 1u << 19;  // in HybridOH3B3
inline constexpr uint32_t kIsOpenH2Blk   = 1u << 20;  // in OpenH3 / HybridOH3B3
inline constexpr uint32_t kNoCell        = 0xFFFFu;
inline constexpr uint32_t kFoldC0        = 0xFFFEu;
inline constexpr uint32_t kFoldSh        = 0xFFFDu;

inline constexpr unsigned kMaxFastOrder = 16;

enum class PipelineKind : uint8_t {
  kGen = 0,
  kOpenH3 = 1,
  kHybridOH3B3 = 2,
};

struct QConst {  // must match FastTreeQConst in shaders/treeshap.metal
  float b3[16][4];
  float weights[16];
  float t[16];
  float s[16];
};

struct Batch {
  unsigned order = 0;
  uint32_t rows_per_lane = 1;  // preferred R for large tiles (1, 2, or 4)
  PipelineKind kind = PipelineKind::kGen;
  bool has_pairs = false;
  bool use_cb = false;
  uint32_t first_piece = 0;
  uint32_t num_pieces = 0;
  QConst qc{};
};

struct Program {
  std::vector<uint32_t> stream;
  std::vector<float> tables;
  std::vector<uint32_t> pieces;
  std::vector<uint32_t> features;
  std::vector<uint32_t> feat_cuts_meta;  // pairs of (offset, count) into all_cuts
  std::vector<int32_t> all_cuts;
  std::vector<int32_t> cells;
  std::vector<uint32_t> t0_meta;  // quads of (local_feat, cuts_off, cuts_len, vals_off)
  std::vector<uint32_t> t0_cuts;
  std::vector<float> t0_vals;
  std::vector<Batch> batches;
  uint32_t num_cells = 0;
  bool has_t0 = false;
  size_t num_splits = 0;
};

// Exact CPU equivalents of FloatToUKey / QuantizeFeature / EvalT0 in shaders/treeshap.metal.
inline uint32_t FloatToUKey(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  return (bits >> 31) ? (0u - bits) : (bits ^ 0x80000000u);
}

inline uint16_t QuantizeFeature(float val, const int32_t* cuts, uint32_t n_cuts) {
  const uint32_t bits = std::bit_cast<uint32_t>(val);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0;
  const int32_t key = std::bit_cast<int32_t>((bits >> 31) ? (0x80000000u - bits) : bits);
  uint32_t lo = 0u, hi = n_cuts;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (cuts[mid] <= key) lo = mid + 1u;
    else hi = mid;
  }
  return static_cast<uint16_t>(lo + 1u);
}

inline float EvalT0Value(float x, const uint32_t* cuts, uint32_t nc,
                         const float* vals, uint32_t vb) {
  const uint32_t uk = FloatToUKey(x);
  if (uk == 0u) return vals[vb + nc + 1u];
  uint32_t lo = 0u, hi = nc;
  while (lo < hi) {
    const uint32_t m = (lo + hi) >> 1;
    if (cuts[m] <= uk) lo = m + 1u;
    else hi = m;
  }
  return vals[vb + lo];
}

struct EndpointRule {
  std::vector<double> t, w;
  double w0 = 0.0;
};

// Left Gauss-Radau rule on [0, 1] with fixed endpoint t = 0 (weight w0) and q interior
// nodes, exact for polynomials of degree <= 2*q.
inline EndpointRule GaussRadau(unsigned q) {
  EndpointRule r;
  const unsigned m = q + 1;
  r.w0 = 1.0 / (static_cast<double>(m) * m);
  if (q == 0) return r;
  for (unsigned i = 0; i < q; ++i) {
    double x = -std::cos(std::numbers::pi * (2.0 * (i + 1.0) - 0.5) / (2.0 * m - 1.0));
    for (int step = 0; step < 100; ++step) {
      double p0 = 1.0, p1 = 0.5 * (3.0 * x - 1.0);
      double val = (q == 1) ? p1 : p0, prev = p0;
      if (q >= 2) {
        for (unsigned k = 1; k < q; ++k) {
          const double dk = static_cast<double>(k);
          const double a1 = 2.0 * (dk + 1.0) * (dk + 2.0) * (2.0 * dk + 1.0);
          const double a2 = (2.0 * dk + 2.0) * ((2.0 * dk + 1.0) * (2.0 * dk + 3.0) * x - 1.0);
          const double a3 = 2.0 * dk * (dk + 1.0) * (2.0 * dk + 3.0);
          const double pk = (a2 * p1 - a3 * p0) / a1;
          p0 = p1;
          p1 = pk;
        }
        val = p1;
        prev = p0;
      }
      const double dq = static_cast<double>(q);
      const double dval =
          (dq * ((2.0 * dq + 1.0) * x + 1.0) * val - 2.0 * dq * (dq + 1.0) * prev) /
          ((2.0 * dq + 1.0) * (x * x - 1.0));
      const double delta = val / dval;
      x -= delta;
      if (std::fabs(delta) < 1e-15) break;
    }
    double lp0 = 1.0, lp1 = x;
    for (unsigned k = 2; k <= m; ++k) {
      const double dk = static_cast<double>(k);
      const double pk = ((2.0 * dk - 1.0) * x * lp1 - (dk - 1.0) * lp0) / dk;
      lp0 = lp1;
      lp1 = pk;
    }
    r.t.push_back(0.5 * (1.0 + x));
    r.w.push_back(0.5 * (1.0 - x) / (static_cast<double>(m) * m * lp0 * lp0));
  }
  return r;
}

inline tree_program::Forest FusePathsWithLimit(const std::vector<PathElement>& paths,
                                               size_t max_piece_splits) {
  using namespace tree_program;
  constexpr float inf = std::numeric_limits<float>::infinity();
  struct Edge {
    int32_t feature, cut;
    int side;
    bool default_left;
    double z;
  };
  Forest forest;
  std::vector<Edge> edges;
  std::vector<std::pair<int32_t, int>> spine;
  for (size_t begin = 0, end; begin < paths.size(); begin = end) {
    edges.clear();
    for (end = begin; end < paths.size() && paths[end].path_idx == paths[begin].path_idx; ++end) {
      const PathElement& e = paths[end];
      if (e.IsRoot()) continue;
      const auto& split = e.split_condition;
      const auto feature = static_cast<int32_t>(e.feature_idx);
      const float lower = split.feature_lower_bound, upper = split.feature_upper_bound;
      const bool missing = split.is_missing_branch, bounded = upper != inf;
      if (bounded) edges.push_back({feature, Key(upper), 0, missing, e.zero_fraction});
      if (!bounded || lower != -inf) {
        edges.push_back({feature, Key(lower), 1, !missing, bounded ? 1.0 : e.zero_fraction});
      }
    }
    if (edges.empty()) continue;

    const int32_t group = paths[begin].group;
    size_t depth = 0;
    bool attach = false;
    if (!forest.trees.empty() && forest.trees.back().group == group) {
      for (; depth < std::min(edges.size(), spine.size()); ++depth) {
        const Node& n = forest.nodes[spine[depth].first];
        const Edge& e = edges[depth];
        if (n.feature != e.feature || n.cut != e.cut || n.default_left != e.default_left) break;
        if (e.side != spine[depth].second) {
          attach = n.child[e.side] == Node::kAbsent;
          break;
        }
        if (n.z[e.side] != e.z) break;
      }
      const size_t splits = forest.trees.back().splits;
      if (splits >= max_piece_splits || (depth < 2 && splits >= max_piece_splits / 2)) {
        attach = false;
      }
    }
    if (!attach) {
      forest.trees.push_back({static_cast<int32_t>(forest.nodes.size()), group});
      spine.clear();
      depth = 0;
    } else {
      spine.resize(depth + 1);
      spine[depth].second = edges[depth].side;
    }
    for (size_t i = depth; i < edges.size(); ++i) {
      const Edge& e = edges[i];
      if (i == spine.size()) {
        const auto id = static_cast<int32_t>(forest.nodes.size());
        if (i > depth) forest.nodes[spine[i - 1].first].child[spine[i - 1].second] = id;
        forest.nodes.push_back({e.feature, e.cut, e.default_left, {1.0 - e.z, 1.0 - e.z}});
        ++forest.trees.back().splits;
        spine.push_back({id, e.side});
      }
      forest.nodes[spine[i].first].z[e.side] = e.z;
    }
    Node& last = forest.nodes[spine.back().first];
    last.child[edges.back().side] = Node::kLeaf;
    last.leaf[edges.back().side] = paths[begin].v;
  }
  return forest;
}

class FastCompiler {
 public:
  FastCompiler(tree_program::Forest forest, size_t num_groups, size_t num_cols)
      : forest_(std::move(forest)), stride_(num_cols + 1), column_(num_cols, -1) {
    prog_.cells.assign(num_groups * stride_, -1);
  }

  static unsigned SnapOrder(unsigned req) {
    for (unsigned c : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 16u}) {
      if (c >= req) return c;
    }
    return 999u;
  }

  static double QCost(unsigned q) {
    if (q == 0) return 0.02;
    return (1.2 + 0.85 * static_cast<double>(q)) / ((q <= 4) ? 1.65 : 1.0);
  }

  std::optional<Program> Run() {
    using namespace tree_program;
    // Collect active features and unique sorted cuts per feature.
    std::set<int32_t> unique_feats;
    for (const Node& n : forest_.nodes) unique_feats.insert(n.feature);
    if (unique_feats.empty() || unique_feats.size() > 0x3FFFu) return std::nullopt;
    for (int32_t f : unique_feats) {
      column_[static_cast<size_t>(f)] = static_cast<int32_t>(prog_.features.size());
      prog_.features.push_back(static_cast<uint32_t>(f));
    }

    std::vector<std::vector<int32_t>> raw_cuts(prog_.features.size());
    for (const Node& n : forest_.nodes) {
      raw_cuts[static_cast<size_t>(column_[static_cast<size_t>(n.feature)])].push_back(n.cut);
    }
    feat_cuts_.resize(raw_cuts.size());
    for (size_t c = 0; c < raw_cuts.size(); ++c) {
      auto& v = raw_cuts[c];
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
      if (v.size() > 0xFFFBu) return std::nullopt;  // must fit uint16 bin space [1..M+2]
      prog_.feat_cuts_meta.push_back(static_cast<uint32_t>(prog_.all_cuts.size()));
      prog_.feat_cuts_meta.push_back(static_cast<uint32_t>(v.size()));
      prog_.all_cuts.insert(prog_.all_cuts.end(), v.begin(), v.end());
      feat_cuts_[c] = std::move(v);
    }
    if (prog_.all_cuts.empty()) prog_.all_cuts.push_back(0);

    // Step 1: Deep-tree Q-stratification (splits deep heterogeneous trees by leaf order).
    std::vector<Tree> q_trees;
    q_trees.reserve(forest_.trees.size());
    for (const Tree tr : forest_.trees) {
      std::unordered_map<uint64_t, unsigned> leaf_q;
      std::vector<int32_t> seen;
      unsigned tmin = 999, tmax = 0;
      bool depth_ok = true;
      auto tag = [&](auto& self, int32_t u) -> void {
        const Node& n = forest_.nodes[u];
        const bool fresh = std::find(seen.begin(), seen.end(), n.feature) == seen.end();
        if (fresh) seen.push_back(n.feature);
        if (seen.size() > 32) {
          depth_ok = false;
        } else {
          for (int s = 0; s < 2; ++s) {
            if (n.child[s] >= 0) {
              self(self, n.child[s]);
            } else if (n.child[s] == Node::kLeaf) {
              const unsigned req = SnapOrder(static_cast<unsigned>(seen.size()) / 2u);
              leaf_q[(static_cast<uint64_t>(static_cast<uint32_t>(u)) << 1) |
                     static_cast<uint64_t>(s)] = req;
              tmin = std::min(tmin, req);
              tmax = std::max(tmax, req);
            }
          }
        }
        if (fresh) seen.pop_back();
      };
      tag(tag, tr.root);
      if (!depth_ok || tmax > kMaxFastOrder) return std::nullopt;
      // Only Q-stratify truly deep trees (tmax >= 5, where dropping to Q <= 4 unlocks R = 2
      // and avoids 2x-3x excess quadrature points). Splitting Q = 4 trees into Q = 3 + Q = 4
      // duplicates upper spines for minimal gain and fragments piece counts.
      if (tmin == tmax || tmax < 5) {
        q_trees.push_back(tr);
        continue;
      }

      auto count_range = [&](unsigned lo, unsigned hi) -> std::pair<size_t, unsigned> {
        unsigned rmax = 0;
        auto rec = [&](auto& self, int32_t u) -> size_t {
          const Node& n = forest_.nodes[u];
          size_t tot = 0;
          bool has = false;
          for (int s = 0; s < 2; ++s) {
            if (n.child[s] >= 0) {
              const size_t sub = self(self, n.child[s]);
              if (sub) {
                has = true;
                tot += sub;
              }
            } else if (n.child[s] == Node::kLeaf) {
              const unsigned q =
                  leaf_q[(static_cast<uint64_t>(static_cast<uint32_t>(u)) << 1) |
                         static_cast<uint64_t>(s)];
              if (q >= lo && q <= hi) {
                has = true;
                rmax = std::max(rmax, q);
              }
            }
          }
          return has ? tot + 1 : 0;
        };
        return {rec(rec, tr.root), rmax};
      };

      auto clone_range = [&](unsigned lo, unsigned hi, size_t& sp) -> int32_t {
        sp = 0;
        auto rec = [&](auto& self, int32_t u) -> int32_t {
          const Node orig = forest_.nodes[u];
          int32_t ch[2] = {Node::kAbsent, Node::kAbsent};
          for (int s = 0; s < 2; ++s) {
            if (orig.child[s] >= 0) {
              ch[s] = self(self, orig.child[s]);
            } else if (orig.child[s] == Node::kLeaf) {
              const unsigned q =
                  leaf_q[(static_cast<uint64_t>(static_cast<uint32_t>(u)) << 1) |
                         static_cast<uint64_t>(s)];
              if (q >= lo && q <= hi) ch[s] = Node::kLeaf;
            }
          }
          if (ch[0] == Node::kAbsent && ch[1] == Node::kAbsent) return Node::kAbsent;
          const int32_t nid = static_cast<int32_t>(forest_.nodes.size());
          Node nn = orig;
          nn.child[0] = ch[0];
          nn.child[1] = ch[1];
          if (ch[0] != Node::kLeaf) nn.leaf[0] = 0.0f;
          if (ch[1] != Node::kLeaf) nn.leaf[1] = 0.0f;
          forest_.nodes.push_back(nn);
          ++sp;
          return nid;
        };
        return rec(rec, tr.root);
      };

      std::vector<std::pair<unsigned, unsigned>> ranges;
      auto optimize = [&](auto& self, unsigned lo, unsigned hi) -> void {
        auto [sp, mx] = count_range(lo, hi);
        if (!sp) return;
        double best_cost = static_cast<double>(sp) * QCost(mx) * 0.90;
        unsigned best_cut = 999;
        for (unsigned c = lo; c < mx; ++c) {
          auto [s1, m1] = count_range(lo, c);
          auto [s2, m2] = count_range(c + 1, mx);
          if (s1 && s2) {
            const double cost =
                static_cast<double>(s1) * QCost(m1) + static_cast<double>(s2) * QCost(m2);
            if (cost < best_cost) {
              best_cost = cost;
              best_cut = c;
            }
          }
        }
        if (best_cut != 999) {
          self(self, lo, best_cut);
          self(self, best_cut + 1, mx);
        } else {
          ranges.push_back({lo, mx});
        }
      };
      optimize(optimize, tmin, tmax);
      if (ranges.size() == 1) {
        q_trees.push_back(tr);
      } else {
        for (auto [lo, hi] : ranges) {
          size_t sp = 0;
          const int32_t r = clone_range(lo, hi, sp);
          if (r >= 0) q_trees.push_back({r, tr.group, sp});
        }
      }
    }

    // Step 2: Classify trees into pure OpenH3, zero-duplication HybridOH3B3, or Gen.
    struct TaggedTree {
      Tree tree;
      PipelineKind kind;
    };
    std::vector<TaggedTree> work_trees;
    work_trees.reserve(q_trees.size());
    constexpr double kHybridOpenThreshold = 0.55;
    for (const Tree& tr : q_trees) {
      if (tr.splits < 4) {
        work_trees.push_back({tr, PipelineKind::kGen});
        continue;
      }
      size_t open_leaves = 0, closed_leaves = 0;
      std::vector<int32_t> anc;
      auto count_open = [&](auto& self, int32_t u, bool has_rep) -> void {
        const Node& n = forest_.nodes[u];
        const bool rep = has_rep || (std::find(anc.begin(), anc.end(), n.feature) != anc.end());
        anc.push_back(n.feature);
        for (int s = 0; s < 2; ++s) {
          if (n.child[s] >= 0) self(self, n.child[s], rep);
          else if (n.child[s] == Node::kLeaf) {
            if (rep) ++closed_leaves;
            else ++open_leaves;
          }
        }
        anc.pop_back();
      };
      count_open(count_open, tr.root, false);
      if (closed_leaves == 0) {
        work_trees.push_back({tr, PipelineKind::kOpenH3});
      } else if (tr.splits >= 8 &&
                 static_cast<double>(open_leaves) /
                         static_cast<double>(std::max<size_t>(1, open_leaves + closed_leaves)) >=
                     kHybridOpenThreshold) {
        work_trees.push_back({tr, PipelineKind::kHybridOH3B3});
      } else {
        work_trees.push_back({tr, PipelineKind::kGen});
      }
    }

    size_.assign(forest_.nodes.size(), 0);
    height_.assign(forest_.nodes.size(), 0);
    expected_.assign(forest_.nodes.size(), 0.0);
    auto compute_attrs = [&](auto& self, int32_t id) -> void {
      if (id < 0 || size_[id]) return;
      const Node& n = forest_.nodes[id];
      size_t s = 1;
      int h = 0;
      double e = 0.0;
      for (int side = 0; side < 2; ++side) {
        if (n.child[side] >= 0) {
          self(self, n.child[side]);
          s += size_[n.child[side]];
          h = std::max(h, height_[n.child[side]]);
          e += n.z[side] * expected_[n.child[side]];
        } else if (n.child[side] == Node::kLeaf) {
          e += n.z[side] * static_cast<double>(n.leaf[side]);
        }
      }
      size_[id] = s;
      height_[id] = 1 + h;
      expected_[id] = e;
    };
    for (auto& wt : work_trees) compute_attrs(compute_attrs, wt.tree.root);

    // Step 3: Assign Legendre vs Left Gauss-Radau order and accumulate t=0 intervals.
    struct T0Interval {
      uint32_t lo, hi;
      bool miss;
      double C, Z;
    };
    std::unordered_map<uint32_t, std::vector<T0Interval>> t0_by_cell;
    std::unordered_map<uint32_t, uint32_t> cell_to_col;

    auto collect_t0 = [&](const Tree& tr, double w0) {
      if (w0 == 0.0) return;
      prog_.has_t0 = true;
      group_ = static_cast<size_t>(tr.group);
      struct FS {
        int32_t lo = kMissingKey, hi = std::numeric_limits<int32_t>::max();
        bool miss = true;
        double z = 1.0;
      };
      std::map<int32_t, FS> path;
      auto dfs = [&](auto& self, int32_t id) -> void {
        const Node& n = forest_.nodes[id];
        const auto it = path.find(n.feature);
        const bool had = it != path.end();
        const FS prev = had ? it->second : FS{};
        for (int s = 0; s < 2; ++s) {
          if (n.child[s] < 0 && n.child[s] != Node::kLeaf) continue;
          FS nxt = prev;
          (s ? nxt.lo : nxt.hi) = std::clamp(n.cut, prev.lo, prev.hi);
          nxt.miss = prev.miss && (n.default_left == (s == 0));
          nxt.z = prev.z * n.z[s];
          path[n.feature] = nxt;
          if (n.child[s] >= 0) {
            self(self, n.child[s]);
          } else {
            const double leaf_w = w0 * static_cast<double>(n.leaf[s]);
            if (!std::isfinite(leaf_w) || std::fabs(leaf_w) >= 1e36) valid_ = false;
            for (const auto& [feat, fs] : path) {
              // Division-free product over all other features on this path.
              double prod_other = 1.0;
              for (const auto& [f2, fs2] : path) {
                if (f2 != feat) prod_other *= fs2.z;
              }
              const uint32_t c = Cell(feat);
              cell_to_col[c] = Col(feat);
              t0_by_cell[c].push_back({
                  fs.lo == kMissingKey ? 0u : UKeyFromInt(fs.lo),
                  fs.hi == std::numeric_limits<int32_t>::max() ? 0xFFFFFFFFu : UKeyFromInt(fs.hi),
                  fs.miss, leaf_w * prod_other, fs.z});
            }
          }
        }
        if (had) path[n.feature] = prev;
        else path.erase(n.feature);
      };
      dfs(dfs, tr.root);
    };

    // Check if the forest contains at least one tree with d >= 2; if every tree is a
    // single-feature stump (d == 1), keep Q=1 Legendre so at least one GPU batch executes.
    // Also estimate distinct active cells vs Radau-eligible splits: when a tiny forest
    // spans thousands of cells (e.g. fashion_mnist-small), scanning t0 in prepare costs
    // far more than saving one quadrature node on a tiny tree pass.
    std::vector<unsigned> tree_depths;
    tree_depths.reserve(work_trees.size());
    std::vector<int32_t> seen;
    bool has_deep_tree = false;
    size_t radau_splits = 0;
    std::set<uint64_t> active_cells_est;
    auto gather_cells_est = [&](auto& self, int32_t u, uint64_t g) -> void {
      if (u < 0) return;
      const Node& n = forest_.nodes[u];
      active_cells_est.insert((g << 32) | static_cast<uint32_t>(n.feature));
      self(self, n.child[0], g);
      self(self, n.child[1], g);
    };
    for (auto& wt : work_trees) {
      seen.clear();
      const unsigned d = MaxFeatures(wt.tree.root, seen);
      if (d > 32) return std::nullopt;
      if (d >= 2) has_deep_tree = true;
      const unsigned ql = SnapOrder(std::max(1u, (d + 1u) / 2u));
      const unsigned qr = (d <= 1) ? 0u : SnapOrder(d / 2u);
      if (qr < ql) radau_splits += wt.tree.splits;
      gather_cells_est(gather_cells_est, wt.tree.root, static_cast<uint64_t>(wt.tree.group));
      tree_depths.push_back(d);
    }
    const bool allow_radau =
        active_cells_est.size() <= 256 || radau_splits >= active_cells_est.size() * 6;

    struct BucketKey {
      unsigned q;
      bool is_radau;
      PipelineKind kind;
      bool operator<(const BucketKey& o) const {
        return std::tie(q, is_radau, kind) < std::tie(o.q, o.is_radau, o.kind);
      }
    };
    std::map<BucketKey, std::vector<const Tree*>> buckets;
    for (size_t i = 0; i < work_trees.size(); ++i) {
      const unsigned d = tree_depths[i];
      const unsigned ql = SnapOrder(std::max(1u, (d + 1u) / 2u));
      const unsigned qr = (d <= 1) ? 0u : SnapOrder(d / 2u);
      if (ql > kMaxFastOrder) return std::nullopt;
      // When t=0 tables are enabled, unify same-Q Legendre trees into Left Gauss-Radau
      // (exact for degree <= 2*q, covering both d = 2*q and d = 2*q + 1) to cut batch
      // count and PSO switches in half without increasing Q.
      const bool prefer_radau = allow_radau && (qr > 0 || (qr < ql && has_deep_tree));
      const unsigned q = prefer_radau ? qr : ql;
      if (prefer_radau && q == 0) {
        collect_t0(work_trees[i].tree, 1.0);
        prog_.num_splits += work_trees[i].tree.splits;
        continue;
      }
      buckets[{q, prefer_radau, work_trees[i].kind}].push_back(&work_trees[i].tree);
    }

    // Consolidate tiny pipeline-kind buckets into an existing sibling bucket at the same
    // (q, is_radau), and fold tiny <= 4-tree buckets up by +1 order when a larger sibling
    // exists, avoiding tiny underfilled GPU dispatches on small/medium batches.
    constexpr size_t kMinSeparateKindTrees = 16;
    constexpr size_t kMinSeparateOrderTrees = 4;
    std::vector<BucketKey> keys_snapshot;
    keys_snapshot.reserve(buckets.size());
    for (const auto& [k, _] : buckets) keys_snapshot.push_back(k);
    for (const BucketKey& k : keys_snapshot) {
      auto it = buckets.find(k);
      if (it == buckets.end() || it->second.size() >= kMinSeparateKindTrees) continue;
      if (k.kind == PipelineKind::kOpenH3) {
        BucketKey dst_hyb{k.q, k.is_radau, PipelineKind::kHybridOH3B3};
        BucketKey dst_gen{k.q, k.is_radau, PipelineKind::kGen};
        if (buckets.count(dst_hyb)) {
          auto& dst = buckets[dst_hyb];
          dst.insert(dst.end(), it->second.begin(), it->second.end());
          buckets.erase(it);
        } else if (buckets.count(dst_gen)) {
          auto& dst = buckets[dst_gen];
          dst.insert(dst.end(), it->second.begin(), it->second.end());
          buckets.erase(it);
        }
      } else if (k.kind == PipelineKind::kHybridOH3B3) {
        BucketKey dst_gen{k.q, k.is_radau, PipelineKind::kGen};
        if (buckets.count(dst_gen)) {
          auto& dst = buckets[dst_gen];
          dst.insert(dst.end(), it->second.begin(), it->second.end());
          buckets.erase(it);
        }
      } else if (k.kind == PipelineKind::kGen) {
        BucketKey dst_hyb{k.q, k.is_radau, PipelineKind::kHybridOH3B3};
        if (buckets.count(dst_hyb) && buckets[dst_hyb].size() >= 32) {
          auto& dst = buckets[dst_hyb];
          dst.insert(dst.end(), it->second.begin(), it->second.end());
          buckets.erase(it);
        }
      }
    }
    keys_snapshot.clear();
    for (const auto& [k, _] : buckets) keys_snapshot.push_back(k);
    for (const BucketKey& k : keys_snapshot) {
      auto it = buckets.find(k);
      if (it == buckets.end() || it->second.size() > kMinSeparateOrderTrees) continue;
      if (k.q >= kMaxFastOrder) continue;
      const unsigned q_next = SnapOrder(k.q + 1u);
      if (q_next > kMaxFastOrder) continue;
      BucketKey candidates[3] = {
          {q_next, k.is_radau, k.kind},
          {q_next, k.is_radau, PipelineKind::kHybridOH3B3},
          {q_next, k.is_radau, PipelineKind::kGen},
      };
      for (const BucketKey& dst_k : candidates) {
        if (dst_k.kind == PipelineKind::kOpenH3 && k.kind != PipelineKind::kOpenH3) continue;
        auto dit = buckets.find(dst_k);
        if (dit != buckets.end() && dit->second.size() > it->second.size()) {
          dit->second.insert(dit->second.end(), it->second.begin(), it->second.end());
          buckets.erase(it);
          break;
        }
      }
    }

    // Step 4: Compile each bucket into instruction stream & tables.
    for (auto& [key, trees] : buckets) {
      const unsigned q = key.q;
      if (key.is_radau) {
        const EndpointRule er = GaussRadau(q);
        for (const Tree* t : trees) collect_t0(*t, er.w0);
        rule_.t = er.t;
        rule_.w = er.w;
      } else {
        rule_ = GaussLegendre(q);
      }

      // Sort by (group, root feature) for better L1/atomic locality.
      std::stable_sort(trees.begin(), trees.end(), [&](const Tree* a, const Tree* b) {
        return std::tie(a->group, forest_.nodes[a->root].feature) <
               std::tie(b->group, forest_.nodes[b->root].feature);
      });

      Batch b{};
      b.order = q;
      b.kind = key.kind;
      b.rows_per_lane = (q <= 2) ? 4u : ((q <= 4) ? 2u : 1u);
      b.use_cb = (key.kind == PipelineKind::kGen) && (q >= 5);
      cur_use_cb_ = b.use_cb;

      b.first_piece = static_cast<uint32_t>(prog_.pieces.size());
      for (unsigned k = 0; k < q; ++k) {
        const double t = rule_.t[k], s = 1.0 - t;
        b.qc.b3[k][0] = static_cast<float>(s * s * s);
        b.qc.b3[k][1] = static_cast<float>(s * s * t);
        b.qc.b3[k][2] = static_cast<float>(s * t * t);
        b.qc.b3[k][3] = static_cast<float>(t * t * t);
        b.qc.weights[k] = static_cast<float>(rule_.w[k] / s);
        b.qc.t[k] = static_cast<float>(t);
        b.qc.s[k] = static_cast<float>(s);
      }

      // Only pack tiny trees together up to kSharedPieceSplits (8) so small batches keep
      // maximum GPU core parallelism without serializing full trees on one SIMD-group.
      constexpr size_t kSharedPieceCap = tree_program::kSharedPieceSplits;

      batch_had_pair_ = false;
      cur_open_spine_ = (key.kind == PipelineKind::kOpenH3);
      size_t splits = 0;
      for (const Tree* t : trees) {
        if (splits == 0 || splits + t->splits > kSharedPieceCap) {
          if (splits) EmitGroup(kEndOfPiece, 0, 0, 0);
          prog_.pieces.push_back(static_cast<uint32_t>(prog_.stream.size() / 4));
          splits = 0;
        }
        group_ = static_cast<size_t>(t->group);
        flags_ = kFreshTree;
        cur_depth_ = 0;
        if (key.kind == PipelineKind::kOpenH3) VisitOH3(t->root);
        else if (key.kind == PipelineKind::kHybridOH3B3) VisitHybrid(t->root);
        else VisitGen(t->root);
        if (!valid_) return std::nullopt;
        prog_.num_splits += t->splits;
        splits += t->splits;
      }
      EmitGroup(kEndOfPiece, 0, 0, 0);
      b.has_pairs = batch_had_pair_;
      b.num_pieces = static_cast<uint32_t>(prog_.pieces.size()) - b.first_piece;
      prog_.batches.push_back(b);
    }

    if (prog_.num_cells > 0xFFFCu) return std::nullopt;

    // Encode bias columns directly as (-2 - group) in cells[] so finish_quad_v2 needs
    // zero integer modulo/division per output column.
    const size_t num_groups = prog_.cells.size() / stride_;
    for (size_t g = 0; g < num_groups; ++g) {
      prog_.cells[g * stride_ + (stride_ - 1)] = -2 - static_cast<int32_t>(g);
    }

    // Step 5: Build per-cell piecewise-constant t=0 lookup tables.
    prog_.t0_meta.assign(std::max<size_t>(1, prog_.num_cells) * 4, 0xFFFFFFFFu);
    if (prog_.has_t0) {
      for (uint32_t c = 0; c < prog_.num_cells; ++c) {
        const auto it = t0_by_cell.find(c);
        if (it == t0_by_cell.end() || it->second.empty()) continue;
        std::vector<uint32_t> cuts;
        for (const auto& iv : it->second) {
          if (iv.lo > 0) cuts.push_back(iv.lo);
          if (iv.hi < 0xFFFFFFFFu) cuts.push_back(iv.hi);
        }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        const size_t n_cuts = cuts.size();
        std::vector<double> diff(n_cuts + 2, 0.0);
        double bv = 0.0, mv = 0.0;
        for (const auto& iv : it->second) {
          bv -= iv.C * iv.Z;
          if (iv.miss) mv += iv.C;
          if (iv.lo < iv.hi) {
            const size_t l =
                iv.lo == 0
                    ? 0
                    : static_cast<size_t>(std::lower_bound(cuts.begin(), cuts.end(), iv.lo) -
                                          cuts.begin()) +
                          1;
            const size_t r =
                iv.hi == 0xFFFFFFFFu
                    ? n_cuts + 1
                    : static_cast<size_t>(std::lower_bound(cuts.begin(), cuts.end(), iv.hi) -
                                          cuts.begin()) +
                          1;
            diff[l] += iv.C;
            diff[r] -= iv.C;
          }
        }
        const uint32_t cb = static_cast<uint32_t>(prog_.t0_cuts.size());
        const uint32_t vb = static_cast<uint32_t>(prog_.t0_vals.size());
        prog_.t0_cuts.insert(prog_.t0_cuts.end(), cuts.begin(), cuts.end());
        double run = bv;
        for (size_t i = 0; i <= n_cuts; ++i) {
          run += diff[i];
          if (!std::isfinite(run) || std::fabs(run) >= 1e36) valid_ = false;
          prog_.t0_vals.push_back(static_cast<float>(run));
        }
        if (!std::isfinite(bv + mv) || std::fabs(bv + mv) >= 1e36) valid_ = false;
        prog_.t0_vals.push_back(static_cast<float>(bv + mv));
        prog_.t0_meta[4 * c] = cell_to_col[c];
        prog_.t0_meta[4 * c + 1] = cb;
        prog_.t0_meta[4 * c + 2] = static_cast<uint32_t>(n_cuts);
        prog_.t0_meta[4 * c + 3] = vb;
      }
    }

    if (prog_.t0_cuts.empty()) prog_.t0_cuts.push_back(0);
    if (prog_.t0_vals.empty()) prog_.t0_vals.push_back(0.0f);
    if (prog_.tables.empty()) prog_.tables.push_back(0.0f);
    if (prog_.stream.empty()) prog_.stream.assign(4, 0u);
    if (prog_.pieces.empty()) prog_.pieces.push_back(0u);

    constexpr size_t kU32Max = std::numeric_limits<uint32_t>::max();
    if (!valid_ || prog_.batches.empty() || prog_.stream.size() / 4 > kU32Max ||
        prog_.tables.size() > kU32Max || prog_.t0_cuts.size() > kU32Max ||
        prog_.t0_vals.size() > kU32Max) {
      return std::nullopt;
    }
    return std::move(prog_);
  }

 private:
  struct Prior {
    int32_t lo = tree_program::kMissingKey;
    int32_t hi = std::numeric_limits<int32_t>::max();
    bool missing = true;
    double z = 1.0;
    bool Open() const { return *this == Prior{}; }
    bool operator==(const Prior&) const = default;
  };
  struct Member {
    const tree_program::Node* node;
    Prior prior;
    unsigned mult = 0;
    int child[2] = {-1, -1};
    unsigned States() const { return prior.Open() ? 2 : 3; }
  };

  static uint32_t UKeyFromInt(int32_t k) {
    return (k == tree_program::kMissingKey) ? 0u : (static_cast<uint32_t>(k) ^ 0x80000000u);
  }
  static uint32_t AsU32(float f) { return std::bit_cast<uint32_t>(f); }
  static uint32_t EncodeStrideCode(unsigned mult) {
    switch (mult) {
      case 0: return 0;
      case 1: return 1;
      case 2: return 2;
      case 3: return 3;
      case 4: return 4;
      case 6: return 5;
      case 9: return 6;
      default: return 0;
    }
  }

  unsigned MaxFeatures(int32_t id, std::vector<int32_t>& seen) const {
    using tree_program::Node;
    const Node& n = forest_.nodes[id];
    const bool fresh = std::find(seen.begin(), seen.end(), n.feature) == seen.end();
    if (fresh) seen.push_back(n.feature);
    size_t most = 0;
    for (int32_t ch : n.child) {
      if (ch >= 0) most = std::max<size_t>(most, MaxFeatures(ch, seen));
      if (ch == Node::kLeaf) most = std::max(most, seen.size());
    }
    if (fresh) seen.pop_back();
    return static_cast<unsigned>(most);
  }

  Prior Find(int32_t f) const {
    for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
      if (it->first == f) return it->second;
    }
    return {};
  }

  static Prior Follow(Prior p, const tree_program::Node& n, int s) {
    (s ? p.lo : p.hi) = std::clamp(n.cut, p.lo, p.hi);
    p.missing = p.missing && n.default_left == (s == 0);
    p.z *= n.z[s];
    return p;
  }

  std::pair<double, double> Coefficients(const Prior& p, const tree_program::Node& n, unsigned st,
                                         int side, unsigned k) const {
    const double t = rule_.t[k], s = 1.0 - t, z = p.z * n.z[side];
    if (st == 2) return {n.z[side], 0.0};
    const double before = s * p.z + t;
    if (static_cast<int>(st) != side) return {s * z / before, -1.0 / before};
    const double after = s * z + t;
    return {after / before, s * p.z * (1.0 - n.z[side]) / (after * before)};
  }

  void Store(double value) {
    if (!std::isfinite(value) || std::fabs(value) >= 1e36) valid_ = false;
    prog_.tables.push_back(static_cast<float>(value));
  }

  uint32_t Col(int32_t f) const { return static_cast<uint32_t>(column_[static_cast<size_t>(f)]); }

  uint32_t Cell(int32_t f) {
    int32_t& c = prog_.cells[group_ * stride_ + static_cast<size_t>(f)];
    if (c < 0) {
      if (prog_.num_cells >= 0xFFFCu) {
        valid_ = false;
        return 0;
      }
      c = static_cast<int32_t>(prog_.num_cells++);
    }
    return static_cast<uint32_t>(c);
  }

  void PushU4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    prog_.stream.insert(prog_.stream.end(), {a, b, c, d});
  }

  uint32_t CutBin(uint32_t col, int32_t cut) const {
    const auto& v = feat_cuts_[col];
    return static_cast<uint32_t>(std::lower_bound(v.begin(), v.end(), cut) - v.begin()) + 2u;
  }

  std::pair<uint32_t, uint32_t> EncodeClosed16(const tree_program::Node& n, const Prior& p) const {
    const uint32_t col = Col(n.feature);
    const uint32_t m = static_cast<uint32_t>(feat_cuts_[col].size());
    const uint32_t lo = (p.lo == tree_program::kMissingKey) ? 1u : CutBin(col, p.lo);
    const uint32_t hi =
        (p.hi == std::numeric_limits<int32_t>::max()) ? (m + 2u) : CutBin(col, p.hi);
    const uint32_t cut = std::clamp(CutBin(col, std::clamp(n.cut, p.lo, p.hi)), lo, hi);
    const uint32_t miss = p.missing ? (n.default_left ? 0u : 1u) : 2u;
    return {(lo & 0xFFFFu) | ((cut - lo) << 16),
            ((hi - lo) & 0xFFFFu) | ((col & 0x3FFFu) << 16) | (miss << 30)};
  }

  uint32_t EncodeOpen16(const tree_program::Node& n) const {
    const uint32_t col = Col(n.feature);
    const uint32_t sub = n.default_left ? 0u : 1u;
    return ((CutBin(col, n.cut) - sub) & 0xFFFFu) | ((col & 0x7FFFu) << 16) | (sub << 31);
  }

  void EmitGroup(uint32_t extra_flags, uint32_t hy, uint32_t hz, uint32_t hw) {
    const uint32_t nfin = static_cast<uint32_t>(finished_.size() / 2);
    const uint32_t nent = static_cast<uint32_t>(entered_.size() / 4);
    if (nfin > 0xFFu || nent > 0xFFu) valid_ = false;
    PushU4(nfin | (nent << 8) | flags_ | extra_flags, hy, hz, hw);
    for (size_t i = 0; i + 4 <= finished_.size(); i += 4) {
      PushU4(finished_[i], finished_[i + 1], finished_[i + 2], finished_[i + 3]);
    }
    if (finished_.size() % 4 == 2) {
      PushU4(finished_[finished_.size() - 2], finished_[finished_.size() - 1], 0u, 0u);
    }
    prog_.stream.insert(prog_.stream.end(), entered_.begin(), entered_.end());
    finished_.clear();
    entered_.clear();
    flags_ = 0;
  }

  template <typename VisitChild>
  void EmitEnter(int32_t id, VisitChild&& visit_child) {
    using tree_program::Node;
    if (!valid_) return;
    const Node& n = forest_.nodes[id];
    const Prior pr = Find(n.feature);
    const int first = n.child[0] >= 0 ? 0 : 1;
    const int second = 1 - first;
    const bool both = n.child[second] >= 0;
    const bool is_open = pr.Open();
    const unsigned states = is_open ? 2u : 3u;
    const unsigned order = static_cast<unsigned>(rule_.t.size());

    if (is_open && both) {
      entered_.insert(entered_.end(), {EncodeOpen16(n), AsU32(static_cast<float>(n.z[0])),
                                       AsU32(static_cast<float>(n.z[1])), 1u});
    } else {
      const uint32_t etbl = static_cast<uint32_t>(prog_.tables.size());
      for (unsigned st = 0; st < states; ++st) {
        for (int s : {first, second}) {
          const double lv =
              (s == first || both) ? 1.0
                                   : (n.child[second] == Node::kLeaf
                                          ? static_cast<double>(n.leaf[second])
                                          : 0.0);
          for (unsigned k = 0; k < order; ++k) {
            Store(Coefficients(pr, n, st, s, k).first * lv);
          }
        }
      }
      if (cur_open_spine_) {
        entered_.insert(entered_.end(), {EncodeOpen16(n), etbl, 0u, 0u});
      } else {
        const auto [a, b] = EncodeClosed16(n, pr);
        entered_.insert(entered_.end(), {a, b, etbl, 0u});
      }
    }

    const uint32_t ftbl = static_cast<uint32_t>(prog_.tables.size());
    uint32_t cw = Cell(n.feature);
    if (cur_open_spine_ || is_open) {
      for (unsigned st = 0; st < 2; ++st) {
        for (unsigned k = 0; k < order; ++k) {
          Store(Coefficients(pr, n, st, static_cast<int>(st), k).second);
        }
      }
      cw |= 0x80000000u | (((both ? second : first) == 0 ? 1u : 0u) << 30);
    } else {
      for (unsigned st = 0; st < states; ++st) {
        for (int s : {both ? second : first, both ? first : second}) {
          for (unsigned k = 0; k < order; ++k) {
            Store(Coefficients(pr, n, st, s, k).second);
          }
        }
      }
    }

    if (++cur_depth_ > static_cast<int>(tree_program::kMaxStack)) {
      valid_ = false;
      --cur_depth_;
      return;
    }
    for (int s : {first, second}) {
      if (n.child[s] >= 0) {
        path_.push_back({n.feature, Follow(pr, n, s)});
        visit_child(n.child[s]);
        path_.pop_back();
      }
    }
    --cur_depth_;
    finished_.push_back(ftbl);
    finished_.push_back(cw);
  }

  void EmitOpenLeafBlock(int32_t id) {
    using tree_program::Node;
    int32_t nid[7] = {-1, -1, -1, -1, -1, -1, -1};
    float lv[7] = {};
    nid[0] = id;
    auto fill = [&](int par, int ch, int side) {
      const int32_t p = nid[par];
      if (p < 0) {
        lv[ch] = lv[par];
        return;
      }
      const Node& pn = forest_.nodes[p];
      if (pn.child[side] >= 0) nid[ch] = pn.child[side];
      else if (pn.child[side] == Node::kLeaf) lv[ch] = pn.leaf[side];
      else lv[ch] = 0.0f;
    };
    fill(0, 1, 0);
    fill(0, 2, 1);
    fill(1, 3, 0);
    fill(1, 4, 1);
    fill(2, 5, 0);
    fill(2, 6, 1);

    uint32_t cs[7], sw[7];
    for (int i = 0; i < 7; ++i) {
      if (nid[i] < 0) {
        cs[i] = kNoCell;
        sw[i] = 0;
      } else {
        cs[i] = Cell(forest_.nodes[nid[i]].feature);
        sw[i] = EncodeOpen16(forest_.nodes[nid[i]]);
      }
    }
    auto gz = [&](int pos) -> std::pair<float, float> {
      if (nid[pos] < 0) return {1.0f, 0.0f};
      return {static_cast<float>(forest_.nodes[nid[pos]].z[0]),
              static_cast<float>(forest_.nodes[nid[pos]].z[1])};
    };
    const auto [zL0, zR0] = gz(0);
    const auto [zL1, zR1] = gz(1);
    const auto [zL2, zR2] = gz(2);

    if (height_[id] <= 2) {
      float e[4] = {};
      for (int j = 0; j < 4; ++j) {
        e[j] = lv[3 + j];
        if (!std::isfinite(e[j]) || std::fabs(e[j]) >= 1e36f) valid_ = false;
      }
      EmitGroup((cur_depth_ == 0 ? kRootBlock : 0u) | kIsOpenH2Blk,
                (cs[0] & 0xFFFFu) | (cs[1] << 16), cs[2] & 0xFFFFu, 0u);
      PushU4(sw[0], sw[1], sw[2], 0u);
      PushU4(AsU32(zL0), AsU32(zR0), AsU32(zL1), AsU32(zR1));
      PushU4(AsU32(zL2), AsU32(zR2), AsU32(e[0]), AsU32(e[1]));
      PushU4(AsU32(e[2]), AsU32(e[3]), 0u, 0u);
      return;
    }

    float v[8] = {}, e[4] = {};
    for (int j = 0; j < 4; ++j) {
      const int pos = 3 + j;
      if (nid[pos] < 0) {
        v[2 * j] = v[2 * j + 1] = e[j] = lv[pos];
      } else {
        const Node& cn = forest_.nodes[nid[pos]];
        v[2 * j] = (cn.child[0] == Node::kLeaf) ? cn.leaf[0] : 0.0f;
        v[2 * j + 1] = (cn.child[1] == Node::kLeaf) ? cn.leaf[1] : 0.0f;
        e[j] = static_cast<float>(expected_[nid[pos]]);
      }
      if (!std::isfinite(v[2 * j]) || std::fabs(v[2 * j]) >= 1e36f ||
          !std::isfinite(v[2 * j + 1]) || std::fabs(v[2 * j + 1]) >= 1e36f ||
          !std::isfinite(e[j]) || std::fabs(e[j]) >= 1e36f) {
        valid_ = false;
      }
    }
    EmitGroup(cur_depth_ == 0 ? kRootBlock : 0u, (cs[0] & 0xFFFFu) | (cs[1] << 16),
              (cs[2] & 0xFFFFu) | (cs[3] << 16), (cs[4] & 0xFFFFu) | (cs[5] << 16));
    PushU4(sw[0], sw[1], sw[2], cs[6]);
    PushU4(sw[3], sw[4], sw[5], sw[6]);
    PushU4(AsU32(zL0), AsU32(zR0), AsU32(zL1), AsU32(zR1));
    PushU4(AsU32(zL2), AsU32(zR2), AsU32(e[0]), AsU32(e[1]));
    PushU4(AsU32(e[2]), AsU32(e[3]), AsU32(v[0]), AsU32(v[1]));
    PushU4(AsU32(v[2]), AsU32(v[3]), AsU32(v[4]), AsU32(v[5]));
    PushU4(AsU32(v[6]), AsU32(v[7]), 0u, 0u);
  }

  void VisitOH3(int32_t id) {
    if (!valid_) return;
    if (height_[id] <= 3) {
      EmitOpenLeafBlock(id);
      return;
    }
    EmitEnter(id, [this](int32_t ch) { VisitOH3(ch); });
  }

  bool AllOpenSubtree(int32_t id, std::vector<int32_t>& extra) const {
    if (id < 0) return true;
    const tree_program::Node& n = forest_.nodes[id];
    if (!Find(n.feature).Open()) return false;
    if (std::find(extra.begin(), extra.end(), n.feature) != extra.end()) return false;
    extra.push_back(n.feature);
    const bool ok = AllOpenSubtree(n.child[0], extra) && AllOpenSubtree(n.child[1], extra);
    extra.pop_back();
    return ok;
  }

  void VisitHybrid(int32_t id) {
    using tree_program::kBlockSplits;
    if (!valid_) return;
    if (height_[id] <= 3) {
      std::vector<int32_t> extra;
      if (AllOpenSubtree(id, extra)) {
        EmitOpenLeafBlock(id);
        return;
      }
    }
    if (size_[id] <= kBlockSplits) {
      const BuiltB3 b = BuildB3(id, kNoCell, kNoCell, false);
      EmitGroup(kIsB3Blk, b.tbl_off, (b.cells[0] & 0xFFFFu) | (b.cells[1] << 16),
                (b.cells[2] & 0xFFFFu) | (b.c_pack << 16));
      PushU4(b.w0[0], b.w1[0], b.w0[1], b.w1[1]);
      PushU4(b.w0[2], b.w1[2], 0u, 0u);
      return;
    }
    EmitEnter(id, [this](int32_t ch) { VisitHybrid(ch); });
  }

  struct BuiltB3 {
    uint32_t tbl_off = 0;
    uint32_t cells[3] = {kNoCell, kNoCell, kNoCell};
    uint32_t c_pack = 0;
    uint32_t nc = 3;
    uint32_t w0[3] = {1, 1, 1};
    uint32_t w1[3] = {0, 0, 0};
  };

  BuiltB3 BuildB3(int32_t id, uint32_t fold_c0, uint32_t fold_sh, bool is_left_shared) {
    using tree_program::Node;
    BuiltB3 res;
    std::vector<Member> members;
    auto collect = [&](auto& self, int32_t cur) -> int {
      const int idx = static_cast<int>(members.size());
      const Node& n = forest_.nodes[cur];
      const Prior pr = Find(n.feature);
      members.push_back({&n, pr});
      for (int s = 0; s < 2; ++s) {
        if (n.child[s] >= 0) {
          path_.push_back({n.feature, Follow(pr, n, s)});
          members[idx].child[s] = self(self, n.child[s]);
          path_.pop_back();
        }
      }
      return idx;
    };
    collect(collect, id);

    uint32_t sc[3] = {kNoCell, kNoCell, kNoCell};
    auto has_cell = [&](uint32_t target) {
      for (const auto& m : members) {
        if (Cell(m.node->feature) == target) return true;
      }
      return false;
    };
    if (fold_c0 != kNoCell && has_cell(fold_c0)) sc[0] = fold_c0;
    if (fold_sh != kNoCell && fold_sh != fold_c0 && has_cell(fold_sh)) sc[1] = fold_sh;
    for (const auto& m : members) {
      const uint32_t c = Cell(m.node->feature);
      if (c == sc[0] || c == sc[1] || c == sc[2]) continue;
      for (int s = 0; s < 3; ++s) {
        if (sc[s] == kNoCell) {
          sc[s] = c;
          break;
        }
      }
    }
    uint32_t max_slot = 0;
    for (uint32_t s = 0; s < 3; ++s) {
      if (sc[s] != kNoCell) max_slot = s + 1;
    }
    res.nc = cur_use_cb_ ? std::max(1u, max_slot) : 3u;

    uint32_t m2s[3] = {};
    for (size_t i = 0; i < members.size(); ++i) {
      const uint32_t c = Cell(members[i].node->feature);
      for (uint32_t s = 0; s < 3; ++s) {
        if (sc[s] == c) {
          m2s[i] = s;
          break;
        }
      }
    }

    const unsigned order = static_cast<unsigned>(rule_.t.size());
    const unsigned row_len = (res.nc + 1u) * order;
    unsigned nr = 1;
    for (auto& m : members) {
      m.mult = nr;
      nr *= m.States();
    }
    res.tbl_off = static_cast<uint32_t>(prog_.tables.size());
    prog_.tables.resize(static_cast<size_t>(res.tbl_off) + static_cast<size_t>(nr) * row_len,
                        0.0f);
    std::vector<unsigned> st(members.size());
    for (unsigned row = 0; row < nr; ++row) {
      unsigned tmp = row;
      for (size_t i = 0; i < members.size(); ++i) {
        st[i] = tmp % members[i].States();
        tmp /= members[i].States();
      }
      for (unsigned k = 0; k < order; ++k) {
        double phi[3] = {};
        auto eval = [&](auto& self, int idx, double in) -> double {
          const Member& m = members[idx];
          double tot = 0.0;
          for (int s = 0; s < 2; ++s) {
            const auto [fac, d] = Coefficients(m.prior, *m.node, st[idx], s, k);
            double c = 0.0;
            if (m.child[s] >= 0) c = self(self, m.child[s], in * fac);
            else if (m.node->child[s] == Node::kLeaf) c = in * fac * static_cast<double>(m.node->leaf[s]);
            else continue;
            tot += c;
            phi[idx] += d * c;
          }
          return tot;
        };
        const double sv = eval(eval, 0, 1.0);
        double up[3] = {};
        for (size_t i = 0; i < members.size(); ++i) up[m2s[i]] += phi[i];
        if (!std::isfinite(sv) || std::fabs(sv) >= 1e36 ||
            !std::isfinite(up[0]) || std::fabs(up[0]) >= 1e36 ||
            !std::isfinite(up[1]) || std::fabs(up[1]) >= 1e36 ||
            !std::isfinite(up[2]) || std::fabs(up[2]) >= 1e36) {
          valid_ = false;
        }
        float* dst = prog_.tables.data() + static_cast<size_t>(res.tbl_off) +
                     static_cast<size_t>(row) * row_len;
        dst[k] = static_cast<float>(sv);
        dst[order + k] = static_cast<float>(up[0]);
        if (res.nc >= 2) dst[2 * order + k] = static_cast<float>(up[1]);
        if (res.nc >= 3) dst[3 * order + k] = static_cast<float>(up[2]);
      }
    }

    for (unsigned s = 0; s < 3; ++s) {
      const uint32_t c = sc[s];
      if (c == kNoCell) res.cells[s] = kNoCell;
      else if (s == 0 && c == fold_c0) res.cells[0] = kFoldC0;
      else if (s == 1 && is_left_shared && c == fold_sh) res.cells[1] = kFoldSh;
      else res.cells[s] = c;
    }

    uint32_t codes[3] = {};
    for (unsigned i = 0; i < 3; ++i) {
      if (i < members.size()) {
        codes[i] = EncodeStrideCode(members[i].mult);
        const auto [a, b] = EncodeClosed16(*members[i].node, members[i].prior);
        res.w0[i] = a;
        res.w1[i] = b;
      }
    }
    res.c_pack = (codes[0] & 7u) | ((codes[1] & 7u) << 3) | ((codes[2] & 7u) << 6);
    return res;
  }

  BuiltB3 BuildLeafB3(float leaf_val) {
    BuiltB3 res;
    res.nc = cur_use_cb_ ? 1u : 3u;
    const unsigned order = static_cast<unsigned>(rule_.t.size());
    const unsigned row_len = (res.nc + 1u) * order;
    res.tbl_off = static_cast<uint32_t>(prog_.tables.size());
    prog_.tables.resize(static_cast<size_t>(res.tbl_off) + row_len, 0.0f);
    if (!std::isfinite(leaf_val) || std::fabs(leaf_val) >= 1e36f) valid_ = false;
    for (unsigned k = 0; k < order; ++k) prog_.tables[res.tbl_off + k] = leaf_val;
    res.c_pack = 0u;  // s0 = s1 = s2 = 0 -> skips all keys2 loads
    return res;
  }

  void VisitGen(int32_t id) {
    using tree_program::kBlockSplits;
    using tree_program::Node;
    if (!valid_) return;
    if (size_[id] <= kBlockSplits) {
      const BuiltB3 b = BuildB3(id, kNoCell, kNoCell, false);
      EmitGroup(b.nc << kB3NcShift, b.tbl_off,
                (b.cells[0] & 0xFFFFu) | (b.cells[1] << 16),
                (b.cells[2] & 0xFFFFu) | (b.c_pack << 16));
      PushU4(b.w0[0], b.w1[0], b.w0[1], b.w1[1]);
      PushU4(b.w0[2], b.w1[2], 0u, 0u);
      return;
    }
    const Node& n = forest_.nodes[id];
    const bool okL = n.child[0] < 0 || size_[n.child[0]] <= kBlockSplits;
    const bool okR = n.child[1] < 0 || size_[n.child[1]] <= kBlockSplits;
    if (okL && okR) {
      batch_had_pair_ = true;
      const Prior p0 = Find(n.feature);
      const bool is_open0 = p0.Open();
      const unsigned states = is_open0 ? 2u : 3u;
      const unsigned order = static_cast<unsigned>(rule_.t.size());
      uint32_t hy = 0, p0x = 0, p0y = 0;
      if (is_open0) {
        hy = EncodeOpen16(n);
        p0x = AsU32(static_cast<float>(n.z[0]));
        p0y = AsU32(static_cast<float>(n.z[1]));
      } else {
        hy = static_cast<uint32_t>(prog_.tables.size());
        for (unsigned st = 0; st < states; ++st) {
          for (unsigned k = 0; k < order; ++k) Store(Coefficients(p0, n, st, 0, k).first);
          for (unsigned k = 0; k < order; ++k) Store(Coefficients(p0, n, st, 1, k).first);
          for (unsigned k = 0; k < order; ++k) {
            const auto [f, c] = Coefficients(p0, n, st, 0, k);
            Store(f * c);
          }
          for (unsigned k = 0; k < order; ++k) {
            const auto [f, c] = Coefficients(p0, n, st, 1, k);
            Store(f * c);
          }
        }
        const auto [a, b] = EncodeClosed16(n, p0);
        p0x = a;
        p0y = b;
      }

      const uint32_t c0 = Cell(n.feature);
      uint32_t fsh = kNoCell;
      if (n.child[0] >= 0 && n.child[1] >= 0) {
        std::set<uint32_t> cL, cR;
        auto gather_cells = [&](auto& self, int32_t u, std::set<uint32_t>& s) -> void {
          if (u < 0) return;
          s.insert(Cell(forest_.nodes[u].feature));
          self(self, forest_.nodes[u].child[0], s);
          self(self, forest_.nodes[u].child[1], s);
        };
        gather_cells(gather_cells, n.child[0], cL);
        gather_cells(gather_cells, n.child[1], cR);
        for (uint32_t c : cL) {
          if (c != c0 && cR.count(c)) {
            fsh = c;
            break;
          }
        }
      }

      BuiltB3 bL, bR;
      if (n.child[0] >= 0) {
        path_.push_back({n.feature, Follow(p0, n, 0)});
        bL = BuildB3(n.child[0], c0, fsh, true);
        path_.pop_back();
      } else {
        bL = BuildLeafB3(n.child[0] == Node::kLeaf ? n.leaf[0] : 0.0f);
      }
      if (n.child[1] >= 0) {
        path_.push_back({n.feature, Follow(p0, n, 1)});
        bR = BuildB3(n.child[1], c0, fsh, false);
        path_.pop_back();
      } else {
        bR = BuildLeafB3(n.child[1] == Node::kLeaf ? n.leaf[1] : 0.0f);
      }

      EmitGroup(is_open0 ? kIsOpenPairBlk : kIsPairBlk, hy,
                (c0 & 0xFFFFu) | (bL.cells[0] << 16),
                (bL.cells[1] & 0xFFFFu) | (bL.cells[2] << 16));
      PushU4(p0x, p0y, bL.tbl_off, bR.tbl_off);
      PushU4((bR.cells[0] & 0xFFFFu) | (bR.cells[1] << 16),
             (bR.cells[2] & 0xFFFFu) | (bL.c_pack << 16), bR.c_pack,
             (bL.nc & 3u) | ((bR.nc & 3u) << 2));
      PushU4(bL.w0[0], bL.w1[0], bL.w0[1], bL.w1[1]);
      PushU4(bL.w0[2], bL.w1[2], bR.w0[0], bR.w1[0]);
      PushU4(bR.w0[1], bR.w1[1], bR.w0[2], bR.w1[2]);
      return;
    }
    EmitEnter(id, [this](int32_t ch) { VisitGen(ch); });
  }

  tree_program::Forest forest_;
  size_t stride_;
  size_t group_ = 0;
  tree_program::Rule rule_;
  Program prog_;
  std::vector<int32_t> column_;
  std::vector<std::vector<int32_t>> feat_cuts_;
  std::vector<size_t> size_;
  std::vector<int> height_;
  std::vector<double> expected_;
  std::vector<std::pair<int32_t, Prior>> path_;
  std::vector<uint32_t> finished_, entered_;
  uint32_t flags_ = 0;
  int cur_depth_ = 0;
  bool batch_had_pair_ = false;
  bool cur_open_spine_ = false;
  bool cur_use_cb_ = false;
  bool valid_ = true;
};

inline std::optional<Program> Compile(const std::vector<PathElement>& paths, size_t num_groups,
                                      size_t num_cols, size_t path_elements) {
  constexpr size_t kMaxCells = size_t{1} << 28;
  if (num_cols >= kMaxCells || num_groups > kMaxCells / (num_cols + 1)) return std::nullopt;
  const auto by_path = [](const PathElement& a, const PathElement& b) {
    return a.path_idx < b.path_idx;
  };
  auto fuse = [&](const std::vector<PathElement>& sorted_paths) {
    // Keep piece limit close to tree_program::kPieceSplits so small/medium batches stay
    // well-parallelized while allowing ~128-split deep subtrees to stay intact.
    constexpr size_t kFastPieceSplits = 144;
    return FusePathsWithLimit(sorted_paths, kFastPieceSplits);
  };
  tree_program::Forest forest;
  if (std::is_sorted(paths.begin(), paths.end(), by_path)) {
    forest = fuse(paths);
  } else {
    std::vector<PathElement> sorted = paths;
    std::stable_sort(sorted.begin(), sorted.end(), by_path);
    forest = fuse(sorted);
  }
  if (forest.trees.empty() || forest.nodes.size() > path_elements) return std::nullopt;
  return FastCompiler(std::move(forest), num_groups, num_cols).Run();
}

}  // namespace metal_treeshap::fast_tree_program
