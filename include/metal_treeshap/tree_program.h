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
