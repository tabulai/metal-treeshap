#if !defined(__APPLE__)

#include <iostream>
int main() {
  std::cout << "SKIP: Metal host tests require macOS\n";
  return 0;
}

#else

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include "../src/metal_host.hpp"

#include <unistd.h>  // getpagesize

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../reference/reference_shap.h"
#include "random_paths.h"

using namespace metal_treeshap;

namespace {

int checks = 0;

void Check(bool condition, const char* message) {
  ++checks;
  if (!condition) throw std::runtime_error(message);
}

void Throws(const std::function<void()>& fn, const char* message) {
  ++checks;
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(message);
}

std::string ReadFile(const char* path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error(std::string("cannot open shader: ") + path);
  std::stringstream out;
  out << in.rdbuf();
  return out.str();
}

PathElement Element(uint64_t path, int64_t feature, double zero_fraction, float leaf,
                    XgboostSplitCondition condition = {}) {
  PathElement e;
  e.path_idx = path;
  e.feature_idx = feature;
  e.group = 0;
  e.zero_fraction = zero_fraction;
  e.v = leaf;
  e.split_condition = condition;
  return e;
}

void CheckClose(const std::vector<float>& actual, const std::vector<float>& expected,
                float tolerance, const char* message) {
  Check(actual.size() == expected.size(), "output size mismatch");
  for (size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > tolerance) {
      throw std::runtime_error(std::string(message) + " at index " + std::to_string(i) +
                               ": got " + std::to_string(actual[i]) + ", expected " +
                               std::to_string(expected[i]));
    }
  }
  ++checks;
}

// At 4,096 path features auto switches at 2,048 rows. Each balanced stump contributes
// x / 2048 on inputs +/-1, so the full result is exact without a large reference pass.
void TestTreeKernelCrossover(Explainer& explainer) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<PathElement> paths;
  for (size_t i = 0; i < 4096; ++i) {
    const bool right = i % 2 != 0;
    const float value = (right ? 1.0f : -1.0f) / 2048;
    paths.push_back(Element(i, -1, 1.0, value));
    paths.push_back(Element(i, 0, 0.5, value, {right ? 0.0f : -inf, right ? inf : 0.0f, right}));
  }
  auto model = explainer.Compile(paths, 1, 1, {0.0});
  constexpr size_t rows = 2049;
  std::vector<float> x(rows, -1.0f), expected(2 * rows);
  x.back() = 1.0f;
  for (size_t i = 0; i < rows; ++i) expected[2 * i] = x[i];
  // The largest tile selects the kernel even when the last tile is tiny.
  for (size_t tile : {2047, 2048}) {
    explainer.set_atomic_tile_rows(tile);
    std::vector<float> actual(2 * rows, -77.0f);
    const auto tm = explainer.Explain(*model, x.data(), rows, actual.data());
    Check(std::strcmp(tm.tree_kernel, tile == 2047 ? "fused" : "compact") == 0,
          "wrong tree kernel at tile crossover");
    Check(tm.atomic_tile_rows == tile && tm.atomic_tiles == 2, "wrong crossover tile geometry");
    CheckClose(actual, expected, 1e-5f, "tree kernel crossover mismatch");
  }
  explainer.set_atomic_tile_rows(0);
}

// Both tree programs on random forests, for batches and tiles around the sizes at which
// the layout, the number of rows per lane and the device of the transposing passes change.
void TestTreePrograms(Explainer& explainer) {
  std::mt19937 rng(42);
  const testing::ForestOptions forests[] = {
      {.trees = 3, .max_depth = 2, .features = 3},                 // stays on the CPU longest
      {.trees = 40, .max_depth = 7, .features = 12, .groups = 3},  // several orders
      {.trees = 3, .max_depth = 25, .features = 60, .leaf_chance = 0.4},
      {.trees = 20, .max_depth = 8, .features = 3, .dropped_leaves = 0.2},
  };
  for (const auto& options : forests) {
    const auto paths = testing::RandomPaths(rng, options);
    const auto features = static_cast<size_t>(options.features);
    const auto groups = static_cast<size_t>(options.groups);
    const std::vector<double> intercepts(groups, 0.375);
    constexpr size_t max_rows = 1300;
    const auto X = testing::RandomRows(rng, paths, max_rows, features);
    const size_t stride = groups * (features + 1);
    const Preprocessed pp = Preprocess(paths, groups, features);
    std::vector<float> expected(max_rows * stride);
    ShapReference(DenseDataset{X.data(), max_rows, features}, pp, groups, expected.data(),
                  intercepts);

    auto shared = explainer.Compile(paths, groups, features, intercepts);
    auto blitted = explainer.Compile(paths, groups, features, intercepts, ModelStorageMode::kPrivate,
                                    Algorithm::kQuadrature, TreeKernel::kCompact);
    Check(shared->tree_program() || shared->compact_tree_program(), "missing auto tree program");
    Check(blitted->compact_tree_program() && !blitted->tree_program(), "expected compact only");
    auto run = [&](const CompiledModel& model, size_t rows, size_t tile) {
      explainer.set_atomic_tile_rows(tile);
      std::vector<float> actual(rows * stride + 1, -77.0f);
      const auto tm = explainer.Explain(model, X.data(), rows, actual.data());
      if (!model.tree_program()) {
        Check(std::strcmp(tm.tree_kernel, "compact") == 0, "compact kernel not used");
      }
      Check(tm.atomic_tile_rows <= (tile ? tile : rows) &&
                tm.atomic_tiles == (rows + tm.atomic_tile_rows - 1) / tm.atomic_tile_rows,
            "tree tile metadata mismatch");
      Check(actual.back() == -77.0f, "wrote past the output");
      actual.pop_back();
      CheckClose(actual, {expected.begin(), expected.begin() + static_cast<long>(actual.size())},
                 1e-4f, "tree program/reference mismatch");
    };
    for (size_t rows : {size_t{1}, size_t{2}, size_t{31}, size_t{32}, size_t{33}, size_t{63}, size_t{64},
                        size_t{65}, size_t{97}, max_rows}) {
      run(*shared, rows, 0);
      run(*blitted, rows, 0);
      if (rows > 97) continue;
      for (size_t tile : {1, 31, 32, 33, 64}) run(*shared, rows, tile);
    }
    // Untiled small calls above use CPU preparation. Partial tiles require GPU preparation.
    for (size_t tile : {1, 31, 32, 33, 64, 65}) run(*blitted, 2 * tile + 1, tile);
    run(*shared, max_rows, 300);
    explainer.TrimPersistentBuffers();
    run(*shared, 5, 0);
    explainer.set_atomic_tile_rows(0);

    // Overlapping X and output, across several tiles that run on the GPU.
    const size_t page = static_cast<size_t>(getpagesize());
    const size_t bytes = (max_rows * stride * sizeof(float) + page - 1) / page * page;
    void* raw = nullptr;
    Check(posix_memalign(&raw, page, bytes) == 0, "alias allocation failed");
    auto* alias = static_cast<float*>(raw);
    std::copy(X.begin(), X.end(), alias);
    explainer.set_atomic_tile_rows(250);
    const auto tm = explainer.Explain(*shared, alias, max_rows, alias, bytes, bytes);
    explainer.set_atomic_tile_rows(0);
    Check(!tm.x_zero_copy && tm.output_zero_copy && tm.atomic_tiles == 6,
          "aliased tree run used unexpected buffers");
    CheckClose({alias, alias + expected.size()}, expected, 1e-4f, "aliased tree run mismatch");
    std::free(raw);

    // All modes of a fused model, and atomic mode for a model compiled for another one.
    std::vector<float> actual(64 * stride);
    const std::vector<float> head(expected.begin(),
                                  expected.begin() + static_cast<long>(actual.size()));
    for (auto mode : {AccumulationMode::kSimdgroup, AccumulationMode::kDeterministic}) {
      explainer.set_accumulation_mode(mode);
      explainer.Explain(*shared, X.data(), 64, actual.data());
      CheckClose(actual, head, 1e-4f, "fused model failed in another mode");
    }
    auto unfused = explainer.Compile(paths, groups, features, intercepts);
    explainer.set_accumulation_mode(AccumulationMode::kAtomic);
    Check(!unfused->tree_program() && !unfused->compact_tree_program(),
          "deterministic model built a tree program");
    explainer.Explain(*unfused, X.data(), 64, actual.data());
    CheckClose(actual, head, 1e-4f, "unfused atomic mismatch");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " shaders/treeshap.metal\n";
    return 2;
  }

  // The metallib loader must reject a missing file with an exception (the happy path,
  // including the _precise sibling load, runs via the fixture_metal_metallib CTests on
  // machines with the offline Metal toolchain).
  Throws(
      [] {
        Explainer missing_lib("/nonexistent/treeshap.metallib",
                              Explainer::LibraryKind::kMetallibFile);
      },
      "nonexistent metallib accepted");

  Explainer explainer(ReadFile(argv[1]), Explainer::LibraryKind::kSourceString);
  Throws([&] { explainer.set_rows_per_simdgroup(0); }, "zero tuning value accepted");
  Throws([&] { explainer.set_threads_per_threadgroup(31); },
         "non-SIMD threadgroup size accepted");
  Throws([&] { explainer.set_threads_per_threadgroup(96); },
         "unsupported threadgroup size accepted");
  Throws([&] {
    explainer.set_accumulation_mode(static_cast<AccumulationMode>(99));
  }, "invalid accumulation mode accepted");
  Throws([&] { explainer.set_deterministic_scratch_budget_bytes(0); },
         "zero deterministic scratch budget accepted");
  Check(explainer.deterministic_scratch_budget_bytes() ==
            Explainer::kDefaultDeterministicScratchBudgetBytes,
        "wrong default deterministic scratch budget");
  Check(explainer.atomic_tile_rows() == 0, "wrong default atomic tile rows");
  Throws(
      [&] {
        explainer.set_atomic_tile_rows(
            static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1);
      },
      "oversized atomic tile accepted");

  // Empty models are a valid bias-only fast path and never dispatch Metal work.
  auto empty = explainer.Compile({}, 2, 2, {0.25, -0.5});
  Check(empty->empty(), "empty model unexpectedly contains GPU work");
  std::vector<float> x_empty(4, 0.0f), out_empty(12, 99.0f);
  const ExplainTimings empty_tm =
      explainer.Explain(*empty, x_empty.data(), 2, out_empty.data());
  Check(!empty_tm.dispatched, "empty model dispatched GPU work");
  const std::vector<float> empty_expected{
      0, 0, 0.25f, 0, 0, -0.5f, 0, 0, 0.25f, 0, 0, -0.5f};
  CheckClose(out_empty, empty_expected, 0.0f, "bias-only output mismatch");

  // The zero-row API deliberately permits null pointers and performs no work. The CLI
  // rejects empty matrices separately because a CSV cannot communicate num_cols.
  const ExplainTimings zero_tm = explainer.Explain(*empty, nullptr, 0, nullptr);
  Check(!zero_tm.dispatched, "zero-row call dispatched GPU work");
  Throws([&] { (void)explainer.Explain(*empty, nullptr, 1, out_empty.data()); },
         "positive-row null X accepted");

  const double too_large = 2.0 * static_cast<double>(std::numeric_limits<float>::max());
  Throws([&] { (void)explainer.Compile({}, 1, 1, {too_large}); },
         "float-overflowing combined bias accepted");
  Throws([&] {
    (void)explainer.Compile({}, 1, 1, {std::numeric_limits<double>::quiet_NaN()});
  }, "NaN intercept accepted");

  // A one-feature two-leaf tree exercises a real dispatch. Compare every output to the
  // same float recurrence used by the portable oracle, then resize/reuse both persistent
  // buffers and repeat under all three row-bank settings used by fixture validation.
  const std::vector<PathElement> paths{
      Element(0, -1, 1.0, -1.0f),
      Element(0, 0, 0.4, -1.0f,
              XgboostSplitCondition(-std::numeric_limits<float>::infinity(), 0.0f, false)),
      Element(1, -1, 1.0, 2.0f),
      Element(1, 0, 0.6, 2.0f,
              XgboostSplitCondition(0.0f, std::numeric_limits<float>::infinity(), true)),
  };
  const std::vector<double> intercept{0.25};
  auto model = explainer.Compile(paths, 1, 1, intercept);
  auto original = explainer.Compile(paths, 1, 1, intercept, ModelStorageMode::kShared,
                                   Algorithm::kTreeShap);
  Check(model->quadrature_points() == 1 && original->quadrature_points() == 0,
        "quadrature must be the default and treeshap must remain selectable");
  Throws([&] {
    (void)explainer.Compile(paths, 1, 1, intercept, ModelStorageMode::kShared,
                            static_cast<Algorithm>(99));
  }, "invalid algorithm accepted");
  Check(!model->empty(), "non-empty model lost its work");
  // Deterministic metadata is deferred: neither compilation, the eager partial count,
  // nor an atomic-mode Explain may build it — only deterministic use or a stat query.
  Check(!model->deterministic_ready(), "deterministic metadata built eagerly");
  Check(model->deterministic_num_partials() == 2,
        "wrong eager deterministic partial count");
  Check(!model->deterministic_ready(), "eager partial count built the metadata");
  {
    std::vector<float> lazy_x{-1.0f, 1.0f};
    std::vector<float> lazy_out(4, 0.0f);
    explainer.Explain(*model, lazy_x.data(), 2, lazy_out.data());  // default atomic
    Check(!model->deterministic_ready(), "atomic Explain built deterministic metadata");
  }
  Check(model->storage_mode() == ModelStorageMode::kShared,
        "default model storage is not shared");
  Check(model->elements()->storageMode() == MTL::StorageModeShared &&
            model->segments()->storageMode() == MTL::StorageModeShared,
        "shared model buffers have the wrong Metal storage mode");
  Check(model->atomic_writes_per_row() == 2, "wrong baseline atomic-write estimate");
  Check(model->simdgroup_writes_per_row() == 1,
        "wrong SIMD-group atomic-write estimate");
  Check(model->deterministic_num_partials() == 2,
        "wrong deterministic partial count");
  Check(model->deterministic_num_active_cells() == 1,
        "wrong deterministic active-cell count");
  Check(model->deterministic_num_chunks() == 1, "wrong deterministic chunk count");
  Check(model->deterministic_ready(), "stat query did not build deterministic metadata");
  // 2 partial slots + 1 stage-A chunk sum.
  Check(model->deterministic_scratch_bytes_per_row() == 3 * sizeof(float),
        "wrong deterministic scratch bytes per row");
  Check(model->deterministic_slots()->storageMode() == MTL::StorageModeShared &&
            model->deterministic_cells()->storageMode() == MTL::StorageModeShared &&
            model->deterministic_chunks()->storageMode() == MTL::StorageModeShared,
        "shared deterministic buffers have the wrong Metal storage mode");
  auto private_model =
      explainer.Compile(paths, 1, 1, intercept, ModelStorageMode::kPrivate);
  Check(private_model->storage_mode() == ModelStorageMode::kPrivate,
        "private model storage not retained");
  Check(private_model->elements()->storageMode() == MTL::StorageModePrivate &&
            private_model->segments()->storageMode() == MTL::StorageModePrivate,
        "private model buffers have the wrong Metal storage mode");
  Check(private_model->atomic_writes_per_row() == model->atomic_writes_per_row(),
        "storage mode changed baseline traffic estimate");
  Check(private_model->simdgroup_writes_per_row() ==
            model->simdgroup_writes_per_row(),
        "storage mode changed SIMD-group traffic estimate");
  Check(private_model->deterministic_slots()->storageMode() == MTL::StorageModePrivate &&
            private_model->deterministic_cells()->storageMode() ==
                MTL::StorageModePrivate &&
            private_model->deterministic_chunks()->storageMode() ==
                MTL::StorageModePrivate,
        "private deterministic buffers have the wrong Metal storage mode");
  Throws([&] {
    (void)explainer.Compile(paths, 1, 1, intercept,
                            static_cast<ModelStorageMode>(99));
  }, "invalid model storage mode accepted");

  // Rows cover both numeric branches, NaN missing routing, and the +/-inf routing rule
  // (+inf follows only intervals whose upper bound is +infinity; see paths.h).
  const std::vector<float> x{-1.0f, 1.0f, std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()};
  DenseDataset dataset{x.data(), 5, 1};
  const Preprocessed pp = Preprocess(paths, 1, 1);
  std::vector<float> expected(10, 0.0f);
  ShapReference(dataset, pp, 1, expected.data(), intercept);

  for (AccumulationMode accumulation : {AccumulationMode::kAtomic,
                                        AccumulationMode::kSimdgroup,
                                        AccumulationMode::kDeterministic}) {
    explainer.set_accumulation_mode(accumulation);
    for (uint32_t threads_per_tg : {32u, 64u, 128u, 256u}) {
      explainer.set_threads_per_threadgroup(threads_per_tg);
      for (uint32_t rows_per_sg : {1u, 7u, 1024u}) {
        explainer.set_rows_per_simdgroup(rows_per_sg);
        for (const CompiledModel* active_model :
             {model.get(), private_model.get(), original.get()}) {
          std::vector<float> actual(10, -999.0f);
          const ExplainTimings tm =
              explainer.Explain(*active_model, x.data(), 5, actual.data());
          Check(tm.dispatched, "non-empty model did not dispatch");
          CheckClose(actual, expected, 3e-6f, "Metal/reference mismatch");
        }
      }
    }
  }

  // Atomic tiling reuses the deterministic row-offset convention, but writes directly
  // into disjoint output rows. Pin both partial final tiles and full-dispatch equality.
  explainer.set_accumulation_mode(AccumulationMode::kAtomic);
  explainer.set_threads_per_threadgroup(256);
  explainer.set_rows_per_simdgroup(7);
  std::vector<float> atomic_full(10, -5.0f);
  explainer.set_atomic_tile_rows(0);
  const ExplainTimings atomic_full_tm =
      explainer.Explain(*model, x.data(), 5, atomic_full.data());
  Check(atomic_full_tm.atomic_tile_rows == 5 && atomic_full_tm.atomic_tiles == 1,
        "full atomic dispatch metadata mismatch");
  std::vector<float> atomic_tiled(10, -6.0f);
  explainer.set_atomic_tile_rows(2);
  const ExplainTimings atomic_tiled_tm =
      explainer.Explain(*model, x.data(), 5, atomic_tiled.data());
  Check(atomic_tiled_tm.atomic_tile_rows == 2 && atomic_tiled_tm.atomic_tiles == 3,
        "tiled atomic dispatch metadata mismatch");
  Check(std::memcmp(atomic_full.data(), atomic_tiled.data(),
                    atomic_full.size() * sizeof(float)) == 0,
        "atomic output changed with row tiling");
  explainer.set_atomic_tile_rows(0);

  // Page-aligned, page-padded caller buffers take both zero-copy paths: X is wrapped
  // on input and the GPU prefills + writes phis directly, with no copy-back.
  {
    const size_t page = static_cast<size_t>(getpagesize());
    void* x_raw = nullptr;
    void* out_raw = nullptr;
    Check(posix_memalign(&x_raw, page, page) == 0 &&
              posix_memalign(&out_raw, page, page) == 0,
          "aligned test allocation failed");
    std::memcpy(x_raw, x.data(), x.size() * sizeof(float));
    const ExplainTimings aligned_tm =
        explainer.Explain(*model, static_cast<const float*>(x_raw), 5,
                          static_cast<float*>(out_raw), page, page);
    Check(aligned_tm.x_zero_copy && aligned_tm.output_zero_copy,
          "aligned caller buffers did not take the zero-copy paths");
    const std::vector<float> aligned_out(static_cast<float*>(out_raw),
                                         static_cast<float*>(out_raw) + 10);
    CheckClose(aligned_out, expected, 3e-6f, "zero-copy output mismatch");
    std::free(x_raw);
    std::free(out_raw);
  }

  // Aliased caller buffers: when the X and phis ranges overlap, X must fall back to
  // staging so the GPU output prefill cannot clobber the input mid-execution. The
  // aliased region holds X at the front of the (larger) output range.
  {
    const size_t page = static_cast<size_t>(getpagesize());
    void* alias_raw = nullptr;
    Check(posix_memalign(&alias_raw, page, page) == 0, "alias allocation failed");
    float* alias = static_cast<float*>(alias_raw);
    std::memcpy(alias, x.data(), x.size() * sizeof(float));  // X = first 5 floats
    const ExplainTimings alias_tm =
        explainer.Explain(*model, alias, 5, alias, page, page);
    Check(!alias_tm.x_zero_copy, "overlapping X was wrapped zero-copy");
    Check(alias_tm.output_zero_copy, "aliased output lost its zero-copy wrap");
    const std::vector<float> alias_out(alias, alias + 10);
    CheckClose(alias_out, expected, 3e-6f, "aliased-buffer output mismatch");
    std::free(alias_raw);
  }

  TestTreeKernelCrossover(explainer);
  TestTreePrograms(explainer);

  // The deterministic scratch budget is a strict RETAINED cap across both scratch
  // buffers. Switching from a partials-heavy model to a chunks-heavy one must not
  // retain more than the budget (the buffers grow independently).
  {
    explainer.set_accumulation_mode(AccumulationMode::kDeterministic);
    // Model A: 3 paths on one (group, feature) cell -> 3 partials, 1 chunk (12+4 B/row).
    std::vector<PathElement> paths_a;
    for (uint64_t p = 0; p < 3; ++p) {
      paths_a.push_back(Element(p, -1, 1.0, 1.0f));
      paths_a.push_back(Element(p, 0, 0.5, 1.0f,
                                XgboostSplitCondition(0.0f, 1.0f, true)));
    }
    // Model B: 1 path over two features -> 2 partials, 2 cells, 2 chunks (8+8 B/row).
    const std::vector<PathElement> paths_b{
        Element(0, -1, 1.0, 1.0f),
        Element(0, 0, 0.5, 1.0f, XgboostSplitCondition(0.0f, 1.0f, true)),
        Element(0, 1, 0.5, 1.0f, XgboostSplitCondition(0.0f, 1.0f, true)),
    };
    auto model_a = explainer.Compile(paths_a, 1, 1, {0.0});
    auto model_b = explainer.Compile(paths_b, 1, 2, {0.0});
    const size_t budget = 16;  // one row of model A (16 B) and of model B (16 B)
    explainer.set_deterministic_scratch_budget_bytes(budget);
    std::vector<float> xa{0.5f}, out_a(2, 0.0f);
    explainer.Explain(*model_a, xa.data(), 1, out_a.data());
    Check(explainer.deterministic_scratch_capacity_bytes() <= budget,
          "model A scratch exceeded the budget");
    std::vector<float> xb{0.5f, 0.5f}, out_b(3, 0.0f);
    explainer.Explain(*model_b, xb.data(), 1, out_b.data());
    Check(explainer.deterministic_scratch_capacity_bytes() <= budget,
          "retained scratch exceeded the budget after a model-shape switch");
    explainer.set_deterministic_scratch_budget_bytes(
        Explainer::kDefaultDeterministicScratchBudgetBytes);
    explainer.set_accumulation_mode(AccumulationMode::kAtomic);
  }

  // The deferred metadata must also build when a model's FIRST use is a deterministic
  // Explain (no stat query beforehand), including the private-storage deferred blit.
  {
    explainer.set_accumulation_mode(AccumulationMode::kDeterministic);
    auto fresh = explainer.Compile(paths, 1, 1, intercept);
    Check(!fresh->deterministic_ready(), "fresh model built metadata eagerly");
    std::vector<float> fresh_out(10, -1.0f);
    explainer.Explain(*fresh, x.data(), 5, fresh_out.data());
    Check(fresh->deterministic_ready(), "deterministic Explain did not build metadata");
    CheckClose(fresh_out, expected, 3e-6f, "lazy-built deterministic mismatch");
    auto fresh_private =
        explainer.Compile(paths, 1, 1, intercept, ModelStorageMode::kPrivate);
    std::vector<float> fresh_private_out(10, -2.0f);
    explainer.Explain(*fresh_private, x.data(), 5, fresh_private_out.data());
    CheckClose(fresh_private_out, expected, 3e-6f,
               "lazy private deterministic mismatch");
    explainer.set_accumulation_mode(AccumulationMode::kAtomic);
  }

  // A CompiledModel is shareable across Explainers, and the deferred metadata build is
  // call_once-guarded: two explainers racing the FIRST deterministic use of a shared
  // model must both succeed with correct output.
  {
    Explainer second(ReadFile(argv[1]), Explainer::LibraryKind::kSourceString);
    explainer.set_accumulation_mode(AccumulationMode::kDeterministic);
    second.set_accumulation_mode(AccumulationMode::kDeterministic);
    second.set_rows_per_simdgroup(7);
    auto shared_model = explainer.Compile(paths, 1, 1, intercept);
    Check(!shared_model->deterministic_ready(), "shared model built metadata eagerly");
    std::vector<float> out_a(10, -1.0f), out_b(10, -2.0f);
    std::thread race([&] { explainer.Explain(*shared_model, x.data(), 5, out_a.data()); });
    second.Explain(*shared_model, x.data(), 5, out_b.data());
    race.join();
    Check(shared_model->deterministic_ready(), "racing build did not complete");
    CheckClose(out_a, expected, 3e-6f, "shared-model output A mismatch");
    CheckClose(out_b, expected, 3e-6f, "shared-model output B mismatch");
    explainer.set_accumulation_mode(AccumulationMode::kAtomic);
  }

  // Force exactly one row per deterministic tile, then verify bitwise repeatability
  // across 100 dispatches and invariance against a single-tile run. This exercises
  // scratch reuse and the buffer barriers inside one command buffer.
  explainer.set_accumulation_mode(AccumulationMode::kDeterministic);
  explainer.set_threads_per_threadgroup(256);
  explainer.set_rows_per_simdgroup(7);
  explainer.set_deterministic_scratch_budget_bytes(
      model->deterministic_scratch_bytes_per_row());
  Check(explainer.deterministic_scratch_capacity_bytes() == 0,
        "lowering deterministic budget retained an oversized scratch buffer");
  std::vector<float> tiled(10, -1.0f);
  const ExplainTimings tiled_tm =
      explainer.Explain(*model, x.data(), 5, tiled.data());
  Check(tiled_tm.deterministic_tile_rows == 1 && tiled_tm.deterministic_tiles == 5 &&
            tiled_tm.deterministic_scratch_bytes == 3 * sizeof(float) &&
            tiled_tm.deterministic_scratch_capacity_bytes <=
                explainer.deterministic_scratch_budget_bytes(),
        "deterministic one-row tiling metadata mismatch");
  CheckClose(tiled, expected, 3e-6f, "tiled deterministic/reference mismatch");
  for (int repeat = 0; repeat < 100; ++repeat) {
    std::vector<float> repeated(10, -2.0f);
    explainer.Explain(*model, x.data(), 5, repeated.data());
    Check(std::memcmp(repeated.data(), tiled.data(), tiled.size() * sizeof(float)) == 0,
          "deterministic output changed across identical runs");
  }
  explainer.set_deterministic_scratch_budget_bytes(
      Explainer::kDefaultDeterministicScratchBudgetBytes);
  std::vector<float> single_tile(10, -3.0f);
  const ExplainTimings single_tm =
      explainer.Explain(*model, x.data(), 5, single_tile.data());
  Check(single_tm.deterministic_tiles == 1 && single_tm.deterministic_tile_rows == 5,
        "deterministic default budget did not use one tile");
  Check(std::memcmp(single_tile.data(), tiled.data(), tiled.size() * sizeof(float)) == 0,
        "deterministic output changed with tile size");

  // Shrink then grow again after the tuning matrix to exercise persistent capacity reuse
  // and output reset with the non-default strategy.
  std::vector<float> one_row(2, -999.0f);
  explainer.Explain(*private_model, x.data() + 1, 1, one_row.data());
  CheckClose(one_row, {expected[2], expected[3]}, 3e-6f, "single-row reuse mismatch");
  std::vector<float> actual(10, -123.0f);
  explainer.Explain(*private_model, x.data(), 5, actual.data());
  CheckClose(actual, expected, 3e-6f, "repeated-call mismatch");

  // A rejected Explain must throw, not abort: undersized deterministic budgets used to
  // throw between computeCommandEncoder() and endEncoding(), and draining the pool then
  // released the un-ended encoder — a Metal process abort rather than a catchable error.
  explainer.set_deterministic_scratch_budget_bytes(1);  // below one row of partials
  Throws(
      [&] {
        std::vector<float> out(10, 0.0f);
        (void)explainer.Explain(*model, x.data(), 5, out.data());
      },
      "undersized deterministic scratch budget accepted by Explain");
  explainer.set_deterministic_scratch_budget_bytes(
      Explainer::kDefaultDeterministicScratchBudgetBytes);
  std::vector<float> after_reject(10, -7.0f);
  explainer.Explain(*model, x.data(), 5, after_reject.data());
  CheckClose(after_reject, expected, 3e-6f, "post-rejection reuse mismatch");

  std::cout << "ALL " << checks << " METAL HOST TESTS PASSED\n";
  return 0;
}

#endif
