// metal-treeshap: metal-cpp host — compiled-model design and Phase-2 tuning controls.
//
// STATUS: locally built and exercised on an M4 Max. All seven frozen fixtures run through
// this CompiledModel/Explain logic with the shader compiled from source at runtime, with max
// error 6.505e-6 across atomic, SIMD-group, and deterministic accumulation, both
// model-storage modes, 32/64/128/256-thread threadgroups, and broad row-bank sweeps.
// Deterministic mode is additionally pinned by 100 bitwise-identical reruns and one-row
// versus single-tile equality. M4 Max tuning selected atomic/shared/256 rows/256 threads.
//
// Design (review-driven):
//   * CompiledModel: all O(model) work once — validate, preprocess, pack, build canonical
//     deterministic scatter/reduction metadata, optionally blit model buffers private,
//     and compute per-group (path bias + REQUIRED finite model intercept) in fp64.
//   * Explainer: loads the kernel from a .metallib file OR compiles MSL source at
//     runtime (newLibraryWithSource) — the latter is the development path on Macs
//     without the offline Metal toolchain.
//   * Exception safety: constructors acquire every Metal object into local owning
//     guards and transfer to members only after full validation — a throwing
//     constructor never leaks earlier acquisitions (validation_v3 finding).
//   * Atomic quadrature runs a fused tree program (tree_program.h) when the paths of a
//     model share prefixes, as the paths of any tree do. Other models and accumulation
//     modes use the kernels that evaluate one path element per lane.
//   * Explain is serialized by an internal mutex (persistent buffers); all tuning
//     setters take the same mutex, so tuning cannot race a running explanation. Use one
//     Explainer per thread for parallelism.
//   * All uint32 narrowings, byte-size products, and the 1-D dispatch width are checked
//     before any Metal call (grid coordinates are 32-bit in MSL; oversized workloads are
//     rejected with a "batch rows" error rather than silently wrapped — matching the
//     shader's 64-bit work-count arithmetic).
//   * No-throw encoding window: every check or allocation that can throw runs before the
//     compute encoder opens, and EndEncodingGuard ends the encoder during unwinding —
//     releasing an un-ended encoder is a Metal process abort, not a catchable error.
//   * Input zero-copy: newBuffer(bytes:length:options:) COPIES its input; only
//     bytesNoCopy wraps caller memory (page-aligned pointer AND page-multiple length) —
//     used opportunistically, else a persistent staging copy.
//   * Output: write directly into a supplied shared buffer or a page-aligned wrap
//     when possible. Other outputs use a shared staging buffer.
//
// metal-cpp setup: https://developer.apple.com/metal/cpp/ — vendor the headers and define
// NS_PRIVATE_IMPLEMENTATION / MTL_PRIVATE_IMPLEMENTATION / CA_PRIVATE_IMPLEMENTATION in
// exactly one translation unit.
#pragma once
#if defined(__APPLE__)

#include <Metal/Metal.hpp>
#include <unistd.h>  // getpagesize

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../include/metal_treeshap/deterministic.h"
#include "../include/metal_treeshap/paths.h"
#include "../include/metal_treeshap/preprocess.h"
#include "../include/metal_treeshap/tree_program.h"

namespace metal_treeshap {

struct KernelParams {  // must match struct Params in treeshap.metal
  uint32_t num_rows;
  uint32_t row_offset;
  uint32_t num_cols;
  uint32_t num_groups;
  uint32_t num_bins;
  uint32_t rows_per_simdgroup;
};

struct OutputFillParams {  // must match OutputFillParams in treeshap.metal
  uint32_t num_rows;
  uint32_t num_groups;
  uint32_t num_cols;
};

struct TreeKernelParams {  // must match TreeParams in treeshap.metal
  uint32_t num_rows;
  uint32_t row_offset;
  uint32_t num_cols;
  uint32_t num_groups;
  uint32_t num_features;
  uint32_t num_cells;
  uint32_t first_piece;
  uint32_t num_blocks;
  uint32_t width;
};

struct FastTreeKernelParams {  // must match FastTreeParams in treeshap.metal
  uint32_t num_rows;
  uint32_t row_offset;
  uint32_t num_cols;
  uint32_t num_groups;
  uint32_t num_features;
  uint32_t num_cells;
  uint32_t first_piece;
  uint32_t num_blocks;
  uint32_t num_pieces;
  uint32_t width;
  uint32_t scratch_blocks;
};

struct DeterministicKernelParams {  // must match DeterministicParams in treeshap.metal
  uint32_t num_rows;
  uint32_t row_offset;
  uint32_t num_cols;
  uint32_t num_groups;
  uint32_t num_bins;
  uint32_t rows_per_simdgroup;
  uint32_t num_partials;
  uint32_t num_active_cells;
  uint32_t num_chunks;
};

enum class Algorithm { kTreeShap, kQuadrature };
inline constexpr Algorithm kDefaultAlgorithm = Algorithm::kQuadrature;

inline constexpr const char* AlgorithmName(Algorithm algorithm) {
  return algorithm == Algorithm::kQuadrature ? "quadrature" : "treeshap";
}

inline Algorithm ParseAlgorithm(const std::string& value) {
  if (value == "quadrature") return Algorithm::kQuadrature;
  if (value == "treeshap") return Algorithm::kTreeShap;
  throw std::invalid_argument("algorithm must be 'quadrature' or 'treeshap'");
}

// Both tree programs evaluate exact atomic quadrature. Other reducers use paths.
enum class TreeKernel { kAuto, kFused, kCompact };

inline constexpr const char* TreeKernelName(TreeKernel kernel) {
  switch (kernel) {
    case TreeKernel::kFused: return "fused";
    case TreeKernel::kCompact: return "compact";
    default: return "auto";
  }
}

inline TreeKernel ParseTreeKernel(const std::string& value) {
  if (value == "auto") return TreeKernel::kAuto;
  if (value == "fused") return TreeKernel::kFused;
  if (value == "compact") return TreeKernel::kCompact;
  throw std::invalid_argument("tree_kernel must be 'auto', 'fused' or 'compact'");
}

enum class AccumulationMode : uint32_t {
  kAtomic = 0,
  kSimdgroup = 1,
  kDeterministic = 2,
};

enum class ModelStorageMode {
  kShared,
  kPrivate,
};

struct ExplainTimings {
  double upload_s = 0.0;   // X staging copy (0 when the zero-copy path is taken)
  double encode_s = 0.0;   // command encoding + commit
  double gpu_s = 0.0;      // GPUEndTime - GPUStartTime
  double total_s = 0.0;    // wall time of Explain()
  bool x_zero_copy = false;
  bool output_zero_copy = false;  // GPU wrote the caller's phis buffer directly
  bool dispatched = false;  // false for zero-work (bias-only) fast paths
  size_t deterministic_scratch_bytes = 0;
  size_t deterministic_scratch_capacity_bytes = 0;
  size_t deterministic_tile_rows = 0;
  size_t deterministic_tiles = 0;
  size_t atomic_tile_rows = 0;
  size_t atomic_tiles = 0;
  const char* tree_kernel = "none";  // no dispatch for empty input or a bias-only model
};

namespace detail_host {

inline void CheckU32(size_t v, const char* what) {
  if (v > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument(std::string(what) + " does not fit uint32");
  }
}

inline size_t CheckedMul(size_t a, size_t b, const char* what) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
    throw std::invalid_argument(std::string(what) + " size overflows");
  }
  return a * b;
}

// Metal reports the actionable diagnosis (page fault, IOGPU restart, compile detail)
// through NSError; append it so failures are debuggable from the exception alone.
inline std::string AppendNsError(std::string message, NS::Error* error) {
  if (error && error->localizedDescription()) {
    message += ": ";
    message += error->localizedDescription()->utf8String();
  }
  return message;
}

// Scoped autorelease pool (metal-cpp command buffers/encoders are autoreleased).
class ScopedPool {
 public:
  ScopedPool() : pool_(NS::AutoreleasePool::alloc()->init()) {}
  ~ScopedPool() {
    if (pool_) pool_->release();
  }
  ScopedPool(const ScopedPool&) = delete;
  ScopedPool& operator=(const ScopedPool&) = delete;

 private:
  NS::AutoreleasePool* pool_;
};

// Ends a command encoder on scope exit unless End() already ran. Releasing an un-ended
// encoder — e.g. the autorelease pool draining while an exception unwinds — is a Metal
// process abort, not a catchable error, so encoding must be closed on every exit path.
class EndEncodingGuard {
 public:
  explicit EndEncodingGuard(MTL::CommandEncoder* enc) : enc_(enc) {}
  ~EndEncodingGuard() {
    if (enc_) enc_->endEncoding();
  }
  void End() {
    enc_->endEncoding();
    enc_ = nullptr;
  }
  EndEncodingGuard(const EndEncodingGuard&) = delete;
  EndEncodingGuard& operator=(const EndEncodingGuard&) = delete;

 private:
  MTL::CommandEncoder* enc_;
};

// Owns an NS/MTL object during construction; releases it unless Transfer()red. Makes
// throwing constructors leak-free (a throwing ctor never runs the class destructor, so
// members must not own anything until construction can no longer fail).
template <typename T>
class OwnGuard {
 public:
  explicit OwnGuard(T* p = nullptr) : p_(p) {}
  ~OwnGuard() {
    if (p_) p_->release();
  }
  OwnGuard(const OwnGuard&) = delete;
  OwnGuard& operator=(const OwnGuard&) = delete;
  OwnGuard(OwnGuard&& other) noexcept : p_(other.Transfer()) {}
  OwnGuard& operator=(OwnGuard&& other) noexcept {
    if (this != &other) {
      if (p_) p_->release();
      p_ = other.Transfer();
    }
    return *this;
  }
  T* get() const { return p_; }
  T* operator->() const { return p_; }
  explicit operator bool() const { return p_ != nullptr; }
  T* Transfer() {
    T* p = p_;
    p_ = nullptr;
    return p;
  }

 private:
  T* p_;
};

// Copies host arrays into model buffers, through a blit for private storage. Returns
// nothing if an allocation fails.
inline std::vector<OwnGuard<MTL::Buffer>> UploadModel(
    MTL::Device* device, MTL::CommandQueue* queue, ModelStorageMode storage,
    std::initializer_list<std::pair<const void*, size_t>> arrays) {
  using Buffers = std::vector<OwnGuard<MTL::Buffer>>;
  const bool is_private = storage == ModelStorageMode::kPrivate;
  Buffers staging, result;
  for (const auto& [data, bytes] : arrays) {
    staging.emplace_back(device->newBuffer(data, bytes, MTL::ResourceStorageModeShared));
    if (!staging.back()) return {};
    if (!is_private) continue;
    result.emplace_back(device->newBuffer(bytes, MTL::ResourceStorageModePrivate));
    if (!result.back()) return {};
  }
  if (!is_private) return staging;

  if (!queue) throw std::invalid_argument("null Metal command queue");
  ScopedPool pool;
  MTL::CommandBuffer* cmd = queue->commandBuffer();
  if (!cmd) throw std::runtime_error("failed to create model-upload command buffer");
  MTL::BlitCommandEncoder* blit = cmd->blitCommandEncoder();
  if (!blit) throw std::runtime_error("failed to create model-upload blit encoder");
  for (size_t i = 0; i < staging.size(); ++i) {
    blit->copyFromBuffer(staging[i].get(), 0, result[i].get(), 0, staging[i]->length());
  }
  blit->endEncoding();
  cmd->commit();
  cmd->waitUntilCompleted();
  if (cmd->status() == MTL::CommandBufferStatusError) {
    throw std::runtime_error(AppendNsError("private model-buffer upload failed", cmd->error()));
  }
  return result;
}

inline OwnGuard<MTL::ComputePipelineState> MakePipeline(MTL::Device* device,
                                                        MTL::Library* library,
                                                        const char* name) {
  auto* fn_name = NS::String::string(name, NS::UTF8StringEncoding);
  OwnGuard<MTL::Function> fn_g(library->newFunction(fn_name));
  if (!fn_g) throw std::runtime_error(std::string("kernel '") + name + "' not found");
  NS::Error* error = nullptr;
  OwnGuard<MTL::ComputePipelineState> result(
      device->newComputePipelineState(fn_g.get(), &error));
  if (!result) {
    throw std::runtime_error(AppendNsError(
        std::string("failed to create pipeline state for '") + name + "'", error));
  }
  return result;
}

inline OwnGuard<MTL::ComputePipelineState> MakeSpecializedPipeline(
    MTL::Device* device, MTL::Library* library, const char* name,
    MTL::FunctionConstantValues* constants) {
  auto* fn_name = NS::String::string(name, NS::UTF8StringEncoding);
  NS::Error* error = nullptr;
  OwnGuard<MTL::Function> fn_g(library->newFunction(fn_name, constants, &error));
  if (!fn_g) {
    throw std::runtime_error(
        AppendNsError(std::string("kernel '") + name + "' specialization failed", error));
  }
  error = nullptr;
  OwnGuard<MTL::ComputePipelineState> result(
      device->newComputePipelineState(fn_g.get(), &error));
  if (!result) {
    throw std::runtime_error(AppendNsError(
        std::string("failed to create pipeline state for '") + name + "'", error));
  }
  return result;
}

}  // namespace detail_host

// GPU copy of a tree_program::Program.
struct TreeProgramBuffers {
  using Buffer = detail_host::OwnGuard<MTL::Buffer>;
  Buffer stream, tables, pieces;
  Buffer features, cells;  // always shared, the host reads them for small batches
  std::vector<tree_program::Batch> batches;
  uint32_t num_features = 0;
  uint32_t num_cells = 0;
};

// GPU copy of a fast_tree_program::Program, plus host copies of compact tables for CPU
// prepare/finish on small batches (works for both Shared and Private model storage).
struct CompactTreeProgramBuffers {
  using Buffer = detail_host::OwnGuard<MTL::Buffer>;
  Buffer stream, tables, pieces;
  Buffer features, feat_cuts_meta, all_cuts, cells;
  Buffer t0_meta, t0_cuts, t0_vals;
  std::vector<uint32_t> host_features;
  std::vector<uint32_t> host_feat_cuts_meta;
  std::vector<int32_t> host_all_cuts;
  std::vector<int32_t> host_cells;
  std::vector<uint32_t> host_t0_meta;
  std::vector<uint32_t> host_t0_cuts;
  std::vector<float> host_t0_vals;
  std::vector<fast_tree_program::Batch> batches;
  uint32_t num_features = 0;
  uint32_t num_cells = 0;
  uint32_t max_pieces = 0;
  bool has_t0 = false;
};

// All O(model) state, built once and reused across Explain calls. Immutable after
// construction. `intercepts` is REQUIRED (margin-space, finite, one per output group,
// e.g. extract_paths.ExtractedModel.intercepts): omitting it silently truncates XGBoost
// contributions, so there is deliberately no default. Pass explicit zeros for a model
// that truly has no intercept.
class CompiledModel {
 public:
  CompiledModel(MTL::Device* device, MTL::CommandQueue* queue,
                const std::vector<PathElement>& raw_paths, size_t num_groups,
                size_t num_cols, const std::vector<double>& intercepts,
                ModelStorageMode storage_mode = ModelStorageMode::kShared,
                Algorithm algorithm = kDefaultAlgorithm,
                AccumulationMode initial_mode = AccumulationMode::kAtomic,
                TreeKernel tree_kernel = TreeKernel::kAuto)
      : num_groups_(num_groups), num_cols_(num_cols), storage_mode_(storage_mode) {
    if (!device) throw std::invalid_argument("null Metal device");
    if (algorithm != Algorithm::kTreeShap && algorithm != Algorithm::kQuadrature) {
      throw std::invalid_argument("invalid TreeSHAP algorithm");
    }
    if (tree_kernel != TreeKernel::kAuto && tree_kernel != TreeKernel::kCompact &&
        tree_kernel != TreeKernel::kFused) {
      throw std::invalid_argument("invalid tree kernel");
    }
    if (storage_mode != ModelStorageMode::kShared &&
        storage_mode != ModelStorageMode::kPrivate) {
      throw std::invalid_argument("invalid model storage mode");
    }
    if (num_cols == 0) throw std::invalid_argument("num_cols must be > 0");
    if (num_groups == 0) throw std::invalid_argument("num_groups must be > 0");
    // Pre-check BEFORE computing num_cols + 1: at SIZE_MAX the +1 wraps to 0 first.
    if (num_cols >= std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument("num_cols does not fit uint32");
    }
    detail_host::CheckU32(num_groups, "num_groups");
    if (intercepts.size() != num_groups) {
      throw std::invalid_argument("intercepts.size() must equal num_groups (pass explicit "
                                  "zeros for an intercept-free model)");
    }
    for (double v : intercepts) {
      if (!std::isfinite(v)) throw std::invalid_argument("intercepts must be finite");
    }

    Preprocessed pp = Preprocess(raw_paths, num_groups, num_cols);  // validates paths
    if (algorithm == Algorithm::kQuadrature) {
      // The GPU selects the order for each path. Report the maximum after merging
      // duplicate splits. Paths consisting of just a root require no integration.
      static_assert(kBinLimit == 32, "check Metal quadrature orders if path capacity changes");
      size_t depth = 0, max_depth = 0;
      for (const auto& e : pp.elements) {
        depth = e.IsRoot() ? 0 : depth + 1;
        max_depth = std::max(depth, max_depth);
      }
      if (max_depth) quadrature_points_ = std::bit_ceil((max_depth + 1) / 2);
    }
    num_bins_ = pp.num_bins;
    detail_host::CheckU32(num_bins_, "num_bins");
    // Per-row output traffic implied by each strategy. The baseline writes once per
    // non-root element. SIMD-group mode writes once per distinct (group, feature) key in
    // each independently dispatched bin; the same key in different bins still needs a
    // separate atomic because SIMD-groups cannot communicate before the output update.
    for (const auto& e : pp.elements) {
      if (!e.IsRoot()) ++atomic_writes_per_row_;
    }
    // Equal by construction: the deterministic plan assigns one partial slot per
    // non-root element. Keeping the count eager lets root-only fast paths and status
    // queries avoid triggering the deferred plan build below.
    deterministic_num_partials_ = atomic_writes_per_row_;
    {
      // Distinct (group, feature) keys per bin: a bin holds at most kBinLimit elements,
      // so one reused flat vector with sort+unique replaces the per-bin std::set whose
      // node allocations dominated this statistics-only scan.
      std::vector<std::pair<int32_t, int64_t>> keys;
      keys.reserve(kBinLimit);
      for (size_t b = 0; b < pp.num_bins; ++b) {
        keys.clear();
        for (size_t i = pp.bin_segments[b]; i < pp.bin_segments[b + 1]; ++i) {
          const auto& e = pp.elements[i];
          if (!e.IsRoot()) keys.emplace_back(e.group, e.feature_idx);
        }
        std::sort(keys.begin(), keys.end());
        simdgroup_writes_per_row_ += static_cast<size_t>(
            std::unique(keys.begin(), keys.end()) - keys.begin());
      }
    }
    // The deterministic plan (an O(E log E) sort plus GPU buffer uploads) is deferred
    // to first deterministic use: the production default is atomic accumulation, and
    // this work was a measurable share of model-compile latency. See
    // EnsureDeterministicMetadata below.
    bias_.resize(num_groups);
    for (size_t g = 0; g < num_groups; g++) {
      const double combined = pp.bias[g] + intercepts[g];
      // The GPU output is float.  Reject an infinite fp64 sum and a finite value that
      // would become +/-inf during the bias prefill instead of silently poisoning every
      // attribution row for this group.
      if (!std::isfinite(combined) ||
          std::fabs(combined) > static_cast<double>(std::numeric_limits<float>::max())) {
        throw std::invalid_argument(
            "path bias + intercept must be finite and representable as float");
      }
      bias_[g] = combined;
    }

    if (!pp.elements.empty()) {
      // Deferred-build inputs first (this allocation can throw): the plan needs only
      // (path, feature, group) per element in element order. Shared-storage models
      // re-read those fields from the CPU-visible packed element buffer at build time,
      // so only private-storage models retain a compact 12-byte key per element
      // (freed once the plan is built).
      if (storage_mode == ModelStorageMode::kPrivate) {
        deterministic_source_.reserve(pp.elements.size());
        for (const auto& e : pp.elements) {
          deterministic_source_.push_back(DeterministicSourceKey{
              static_cast<uint32_t>(e.path_idx),
              static_cast<int32_t>(e.feature_idx), e.group});
        }
      }

      const std::vector<GpuPathElement> packed = pp.PackForGpu();
      std::vector<float> bias_f32(num_groups);
      for (size_t g = 0; g < num_groups; g++) {
        bias_f32[g] = static_cast<float>(bias_[g]);
      }
      // Guards make every failure path leak-free. Deterministic slot/cell/chunk buffers
      // are NOT built here — see EnsureDeterministicMetadata.
      auto buffers = detail_host::UploadModel(
          device, queue, storage_mode,
          {{packed.data(), detail_host::CheckedMul(packed.size(), sizeof(GpuPathElement),
                                                   "elements")},
           {pp.bin_segments.data(), detail_host::CheckedMul(
                                        pp.bin_segments.size(), sizeof(uint32_t), "segments")}});
      detail_host::OwnGuard<MTL::Buffer> bias_staging(
          device->newBuffer(bias_f32.data(),
                            detail_host::CheckedMul(num_groups, sizeof(float), "bias buffer"),
                            MTL::ResourceStorageModeShared));
      if (buffers.empty() || !bias_staging) {
        throw std::runtime_error("model buffer allocation failed");
      }
      if (quadrature_points_ && initial_mode == AccumulationMode::kAtomic) {
        // The two layouts have different bytecode and feature maps. Build both
        // only for models with a crossover, or if the preferred compiler declines.
        if (tree_kernel == TreeKernel::kFused) {
          BuildTreeProgram(device, queue, raw_paths);
        } else if (tree_kernel == TreeKernel::kCompact) {
          BuildCompactTreeProgram(device, queue, raw_paths);
        } else {
          compact_min_rows_ = CompactCrossover();
          if (compact_min_rows_ > 1) BuildTreeProgram(device, queue, raw_paths);
          if (!trees_ || compact_min_rows_ != kFusedOnly) {
            BuildCompactTreeProgram(device, queue, raw_paths);
          }
          if (compact_min_rows_ == 1 && !compact_trees_) BuildTreeProgram(device, queue, raw_paths);
        }
      }
      elements_ = buffers[0].Transfer();
      segments_ = buffers[1].Transfer();
      bias_buf_ = bias_staging.Transfer();

      // Device and queue are retained so a private-storage model can still blit its
      // deterministic buffers later. Nothing below can throw: a throwing constructor
      // never runs the destructor, so these retains (and the buffer transfers above)
      // must be the final acts of construction.
      device_ = device;
      device_->retain();
      if (queue) {
        queue_ = queue;
        queue_->retain();
      }
    }
  }

  ~CompiledModel() {
    if (elements_) elements_->release();
    if (segments_) segments_->release();
    if (bias_buf_) bias_buf_->release();
    if (deterministic_slots_) deterministic_slots_->release();
    if (deterministic_cells_) deterministic_cells_->release();
    if (deterministic_chunks_) deterministic_chunks_->release();
    if (queue_) queue_->release();
    if (device_) device_->release();
  }
  CompiledModel(const CompiledModel&) = delete;
  CompiledModel& operator=(const CompiledModel&) = delete;
  CompiledModel(CompiledModel&&) = delete;
  CompiledModel& operator=(CompiledModel&&) = delete;

  size_t num_groups() const { return num_groups_; }
  size_t num_cols() const { return num_cols_; }
  size_t num_bins() const { return num_bins_; }
  size_t quadrature_points() const { return quadrature_points_; }
  uint32_t DefaultRowsPerSimdgroup(AccumulationMode mode) const {
    if (quadrature_points_ && mode == AccumulationMode::kAtomic) {
      // Expose more parallelism for tiny models. For wide outputs, limit the
      // working set of concurrently updated rows to improve cache locality.
      if (num_bins_ <= 64) return 16;
      if (num_groups_ * (num_cols_ + 1) >= 4096) return 32;
    }
    return 256;
  }
  const TreeProgramBuffers* tree_program() const { return trees_ ? &*trees_ : nullptr; }
  const CompactTreeProgramBuffers* compact_tree_program() const {
    return compact_trees_ ? &*compact_trees_ : nullptr;
  }

  // Select once for the largest tile, including when the caller caps atomic tile
  // size. A short tail then uses the same row layout and pipelines as the full tiles.
  TreeKernel SelectTreeKernel(size_t tile_rows) const {
    return compact_trees_ && (!trees_ || tile_rows >= compact_min_rows_)
               ? TreeKernel::kCompact
               : TreeKernel::kFused;
  }
  bool empty() const { return elements_ == nullptr; }
  const std::vector<double>& bias() const { return bias_; }
  MTL::Buffer* elements() const { return elements_; }
  MTL::Buffer* segments() const { return segments_; }
  ModelStorageMode storage_mode() const { return storage_mode_; }
  size_t atomic_writes_per_row() const { return atomic_writes_per_row_; }
  size_t simdgroup_writes_per_row() const { return simdgroup_writes_per_row_; }
  MTL::Buffer* bias_buffer() const { return bias_buf_; }
  // Eager: equals the non-root element count, so root-only fast paths and status
  // queries never trigger the deferred plan build.
  size_t deterministic_num_partials() const { return deterministic_num_partials_; }
  // Whether the deferred deterministic metadata has been built (test/status hook).
  bool deterministic_ready() const {
    return deterministic_ready_.load(std::memory_order_acquire);
  }
  // The accessors below build the deterministic plan and its GPU buffers on first use.
  // Thread-safe across Explainers sharing this model (std::call_once); a failed build
  // rethrows and leaves the model retryable.
  size_t deterministic_num_active_cells() const {
    EnsureDeterministicMetadata();
    return deterministic_num_active_cells_;
  }
  size_t deterministic_num_chunks() const {
    EnsureDeterministicMetadata();
    return deterministic_num_chunks_;
  }
  // Partial slots plus one stage-A chunk sum per chunk (see DeterministicPlan).
  size_t deterministic_scratch_bytes_per_row() const {
    EnsureDeterministicMetadata();
    return deterministic_scratch_bytes_per_row_;
  }
  MTL::Buffer* deterministic_slots() const {
    EnsureDeterministicMetadata();
    return deterministic_slots_;
  }
  MTL::Buffer* deterministic_cells() const {
    EnsureDeterministicMetadata();
    return deterministic_cells_;
  }
  MTL::Buffer* deterministic_chunks() const {
    EnsureDeterministicMetadata();
    return deterministic_chunks_;
  }

 private:
  // M4 Max crossover sweep (docs/performance.md). Count non-root elements
  // after merging repeated features. Unlike tree count, this reflects both
  // tree depth and pruning, and is already computed for the pathwise kernel.
  static constexpr size_t kFusedOnly = std::numeric_limits<size_t>::max();
  size_t CompactCrossover() const {
    const size_t work = atomic_writes_per_row_;
    if (work < 4096) return kFusedOnly;  // binning dominates even on long batches
    if (work < 16384) return 2048;
    // Low-order compact blocks pay off even on one row when there is a lot
    // of work per output or enough total work to fill the GPU. High orders
    // still benefit from the simpler fused layout on short batches.
    const size_t outputs = num_groups_ * (num_cols_ + 1);
    if (quadrature_points_ <= 4 && (work >= 524288 || work / outputs >= 8192)) return 1;
    return 512;
  }

  // The program is optional: without it the model still runs, only more slowly.
  void BuildTreeProgram(MTL::Device* device, MTL::CommandQueue* queue,
                        const std::vector<PathElement>& raw_paths) {
    const auto program =
        tree_program::Compile(raw_paths, num_groups_, num_cols_, atomic_writes_per_row_);
    // One block of rows must fit comfortably into the scratch buffer.
    constexpr size_t kMaxScratchColumns = size_t{1} << 20;
    if (!program || program->features.size() + program->num_cells > kMaxScratchColumns) return;
    auto bytes = [](const auto& v) {
      return std::pair<const void*, size_t>(v.data(), v.size() * sizeof(v[0]));
    };
    for (size_t size : {bytes(program->stream).second, bytes(program->tables).second}) {
      if (size > device->maxBufferLength()) return;
    }
    auto code = detail_host::UploadModel(
        device, queue, storage_mode_,
        {bytes(program->stream), bytes(program->tables), bytes(program->pieces)});
    auto maps = detail_host::UploadModel(device, queue, ModelStorageMode::kShared,
                                         {bytes(program->features), bytes(program->cells)});
    if (code.empty() || maps.empty()) return;
    trees_.emplace(TreeProgramBuffers{
        std::move(code[0]), std::move(code[1]), std::move(code[2]), std::move(maps[0]),
        std::move(maps[1]), program->batches, static_cast<uint32_t>(program->features.size()),
        program->num_cells});
  }

  void BuildCompactTreeProgram(MTL::Device* device, MTL::CommandQueue* queue,
                        const std::vector<PathElement>& raw_paths) {
    auto program =
        fast_tree_program::Compile(raw_paths, num_groups_, num_cols_, atomic_writes_per_row_);
    // One block of rows must fit comfortably into the scratch buffer.
    constexpr size_t kMaxScratchColumns = size_t{1} << 20;
    if (!program || program->features.size() + program->num_cells > kMaxScratchColumns) return;
    auto bytes = [](const auto& v) {
      return std::pair<const void*, size_t>(v.data(), v.size() * sizeof(v[0]));
    };
    const size_t max_buf = static_cast<size_t>(device->maxBufferLength());
    for (size_t size : {bytes(program->stream).second, bytes(program->tables).second,
                        bytes(program->all_cuts).second, bytes(program->t0_cuts).second,
                        bytes(program->t0_vals).second}) {
      if (size > max_buf) return;
    }
    auto bufs = detail_host::UploadModel(
        device, queue, storage_mode_,
        {bytes(program->stream), bytes(program->tables), bytes(program->pieces),
         bytes(program->features), bytes(program->feat_cuts_meta), bytes(program->all_cuts),
         bytes(program->cells), bytes(program->t0_meta), bytes(program->t0_cuts),
         bytes(program->t0_vals)});
    if (bufs.size() != 10) return;
    uint32_t max_pieces = 0;
    for (const auto& b : program->batches) max_pieces = std::max(max_pieces, b.num_pieces);
    const auto num_features = static_cast<uint32_t>(program->features.size());
    const uint32_t num_cells = program->num_cells;
    const bool has_t0 = program->has_t0;
    compact_trees_.emplace(CompactTreeProgramBuffers{
        std::move(bufs[0]), std::move(bufs[1]), std::move(bufs[2]), std::move(bufs[3]),
        std::move(bufs[4]), std::move(bufs[5]), std::move(bufs[6]), std::move(bufs[7]),
        std::move(bufs[8]), std::move(bufs[9]), std::move(program->features),
        std::move(program->feat_cuts_meta), std::move(program->all_cuts),
        std::move(program->cells), std::move(program->t0_meta), std::move(program->t0_cuts),
        std::move(program->t0_vals), std::move(program->batches), num_features, num_cells,
        max_pieces, has_t0});
  }

  struct DeterministicSourceKey {  // element-order plan inputs, 12 B vs 48 B PathElement
    uint32_t path_idx;
    int32_t feature_idx;
    int32_t group;
  };

  // Deferred half of construction: the plan sort and the slot/cell/chunk buffer
  // uploads only matter to deterministic mode, which the production default never
  // runs. std::call_once keeps a model shared across Explainers safe; on failure the
  // once flag stays unset, the compact source is untouched, and the next call retries.
  void EnsureDeterministicMetadata() const {
    std::call_once(deterministic_once_, [this] {
      if (elements_ == nullptr) {  // bias-only model: trivially ready, nothing to build
        deterministic_ready_.store(true, std::memory_order_release);
        return;
      }
      // Rebuild the plan inputs: private-storage models use the retained compact keys;
      // shared-storage models re-read the CPU-visible packed element buffer, so they
      // retain nothing at all. Only path/feature/group are consumed by the plan.
      Preprocessed pp;
      if (storage_mode_ == ModelStorageMode::kPrivate) {
        pp.elements.resize(deterministic_source_.size());
        for (size_t i = 0; i < deterministic_source_.size(); ++i) {
          PathElement& e = pp.elements[i];
          e.path_idx = deterministic_source_[i].path_idx;
          e.feature_idx = deterministic_source_[i].feature_idx;
          e.group = deterministic_source_[i].group;
        }
      } else {
        const auto* packed = static_cast<const GpuPathElement*>(elements_->contents());
        const size_t count = elements_->length() / sizeof(GpuPathElement);
        pp.elements.resize(count);
        for (size_t i = 0; i < count; ++i) {
          PathElement& e = pp.elements[i];
          e.path_idx = packed[i].path_idx;
          e.feature_idx = packed[i].feature_idx;
          e.group = packed[i].group;
        }
      }
      DeterministicPlan plan = BuildDeterministicPlan(pp, num_groups_, num_cols_);
      if (plan.num_partials != deterministic_num_partials_) {
        throw std::logic_error(
            "deterministic plan disagrees with the eager partial count");
      }
      detail_host::CheckU32(plan.chunks.size(), "deterministic chunks");
      if (plan.num_partials == 0) {  // root-only: counts stay zero, no buffers
        deterministic_source_.clear();
        deterministic_source_.shrink_to_fit();
        deterministic_ready_.store(true, std::memory_order_release);
        return;
      }
      const size_t slot_bytes = detail_host::CheckedMul(
          plan.partial_slot_by_element.size(), sizeof(uint32_t),
          "deterministic slots");
      // The GPU consumes the CHUNK-space cell ranges (stage B) plus the chunk table
      // (stage A); the slot-space active_cells stay host-side statistics only.
      const size_t cell_bytes = detail_host::CheckedMul(
          plan.chunk_cells.size(), sizeof(DeterministicReductionCell),
          "deterministic cells");
      const size_t chunk_bytes = detail_host::CheckedMul(
          plan.chunks.size(), sizeof(DeterministicReductionChunk),
          "deterministic chunks");
      detail_host::OwnGuard<MTL::Buffer> slot_staging(device_->newBuffer(
          plan.partial_slot_by_element.data(), slot_bytes,
          MTL::ResourceStorageModeShared));
      detail_host::OwnGuard<MTL::Buffer> cell_staging(device_->newBuffer(
          plan.chunk_cells.data(), cell_bytes, MTL::ResourceStorageModeShared));
      detail_host::OwnGuard<MTL::Buffer> chunk_staging(device_->newBuffer(
          plan.chunks.data(), chunk_bytes, MTL::ResourceStorageModeShared));
      if (!slot_staging || !cell_staging || !chunk_staging) {
        throw std::runtime_error("deterministic model staging-buffer allocation failed");
      }
      if (storage_mode_ == ModelStorageMode::kShared) {
        deterministic_slots_ = slot_staging.Transfer();
        deterministic_cells_ = cell_staging.Transfer();
        deterministic_chunks_ = chunk_staging.Transfer();
      } else {
        detail_host::OwnGuard<MTL::Buffer> slot_private(
            device_->newBuffer(slot_bytes, MTL::ResourceStorageModePrivate));
        detail_host::OwnGuard<MTL::Buffer> cell_private(
            device_->newBuffer(cell_bytes, MTL::ResourceStorageModePrivate));
        detail_host::OwnGuard<MTL::Buffer> chunk_private(
            device_->newBuffer(chunk_bytes, MTL::ResourceStorageModePrivate));
        if (!slot_private || !cell_private || !chunk_private) {
          throw std::runtime_error("private deterministic model-buffer allocation failed");
        }
        detail_host::ScopedPool pool;
        MTL::CommandBuffer* cmd = queue_->commandBuffer();  // validated in the ctor
        if (!cmd) throw std::runtime_error("failed to create model-upload command buffer");
        MTL::BlitCommandEncoder* blit = cmd->blitCommandEncoder();
        if (!blit) throw std::runtime_error("failed to create model-upload blit encoder");
        blit->copyFromBuffer(slot_staging.get(), 0, slot_private.get(), 0, slot_bytes);
        blit->copyFromBuffer(cell_staging.get(), 0, cell_private.get(), 0, cell_bytes);
        blit->copyFromBuffer(chunk_staging.get(), 0, chunk_private.get(), 0,
                             chunk_bytes);
        blit->endEncoding();
        cmd->commit();
        cmd->waitUntilCompleted();
        if (cmd->status() == MTL::CommandBufferStatusError) {
          throw std::runtime_error(detail_host::AppendNsError(
              "private model-buffer upload failed", cmd->error()));
        }
        deterministic_slots_ = slot_private.Transfer();
        deterministic_cells_ = cell_private.Transfer();
        deterministic_chunks_ = chunk_private.Transfer();
      }
      deterministic_num_active_cells_ = plan.active_cells.size();
      deterministic_num_chunks_ = plan.chunks.size();
      deterministic_scratch_bytes_per_row_ = plan.ScratchBytesPerRow();
      deterministic_source_.clear();
      deterministic_source_.shrink_to_fit();
      deterministic_ready_.store(true, std::memory_order_release);
    });
  }

  size_t num_groups_, num_cols_, num_bins_ = 0;
  size_t quadrature_points_ = 0;
  std::vector<double> bias_;  // path bias + intercept, fp64, per group
  MTL::Device* device_ = nullptr;        // retained for the deferred build
  MTL::CommandQueue* queue_ = nullptr;   // retained; non-null for private storage
  MTL::Buffer* elements_ = nullptr;
  MTL::Buffer* segments_ = nullptr;
  MTL::Buffer* bias_buf_ = nullptr;      // fp32 per-group bias for the prefill kernel
  std::optional<TreeProgramBuffers> trees_;
  std::optional<CompactTreeProgramBuffers> compact_trees_;
  size_t compact_min_rows_ = 1;
  mutable MTL::Buffer* deterministic_slots_ = nullptr;
  mutable MTL::Buffer* deterministic_cells_ = nullptr;  // CHUNK-space [begin, end)
  mutable MTL::Buffer* deterministic_chunks_ = nullptr;
  ModelStorageMode storage_mode_ = ModelStorageMode::kShared;
  size_t atomic_writes_per_row_ = 0;
  size_t simdgroup_writes_per_row_ = 0;
  size_t deterministic_num_partials_ = 0;
  mutable size_t deterministic_num_active_cells_ = 0;
  mutable size_t deterministic_num_chunks_ = 0;
  mutable size_t deterministic_scratch_bytes_per_row_ = 0;
  mutable std::vector<DeterministicSourceKey> deterministic_source_;
  mutable std::once_flag deterministic_once_;
  mutable std::atomic<bool> deterministic_ready_{false};
};

class Explainer {
 public:
  static constexpr size_t kDefaultDeterministicScratchBudgetBytes =
      size_t{256} * 1024 * 1024;

  enum class LibraryKind {
    kMetallibFile,   // `spec` is a path to a compiled .metallib
    kSourceString,   // `spec` is MSL source (e.g. the contents of shaders/treeshap.metal)
  };

  explicit Explainer(const std::string& spec,
                     LibraryKind kind = LibraryKind::kMetallibFile) {
    // Acquire EVERYTHING into local guards; transfer to members only once nothing else
    // can throw (validation_v3: a throwing constructor leaked earlier acquisitions).
    detail_host::OwnGuard<MTL::Device> device_g(MTL::CreateSystemDefaultDevice());
    if (!device_g) throw std::runtime_error("no Metal device");
    detail_host::OwnGuard<MTL::CommandQueue> queue_g(device_g->newCommandQueue());
    if (!queue_g) throw std::runtime_error("failed to create command queue");

    detail_host::OwnGuard<MTL::ComputePipelineState> pso_g;
    detail_host::OwnGuard<MTL::ComputePipelineState> simdgroup_pso_g;
    detail_host::OwnGuard<MTL::ComputePipelineState> output_fill_pso_g;
    detail_host::OwnGuard<MTL::ComputePipelineState> partial_pso_g;
    detail_host::OwnGuard<MTL::ComputePipelineState> chunk_reduce_pso_g;
    detail_host::OwnGuard<MTL::ComputePipelineState> cell_reduce_pso_g;
    {
      detail_host::ScopedPool pool;  // scope autoreleased strings/errors
      NS::Error* error = nullptr;
      detail_host::OwnGuard<MTL::Library> lib_g;
      detail_host::OwnGuard<MTL::Library> precise_lib_g;
      if (kind == LibraryKind::kMetallibFile) {
        auto* lib_path = NS::String::string(spec.c_str(), NS::UTF8StringEncoding);
        lib_g = detail_host::OwnGuard<MTL::Library>(device_g->newLibrary(lib_path, &error));
        if (!lib_g) {
          throw std::runtime_error(
              detail_host::AppendNsError("failed to load metallib: " + spec, error));
        }
        const size_t suffix = spec.rfind(".metallib");
        const std::string precise_path =
            suffix == std::string::npos
                ? spec + "_precise.metallib"
                : spec.substr(0, suffix) + "_precise.metallib";
        auto* precise_lib_path =
            NS::String::string(precise_path.c_str(), NS::UTF8StringEncoding);
        error = nullptr;
        precise_lib_g = detail_host::OwnGuard<MTL::Library>(
            device_g->newLibrary(precise_lib_path, &error));
        if (!precise_lib_g) {
          throw std::runtime_error(detail_host::AppendNsError(
              "failed to load precise reducer metallib: " + precise_path +
                  " (compile shaders/treeshap.metal with fast math disabled)",
              error));
        }
      } else {
        // Runtime compilation: the tested path on Macs without the offline Metal toolchain.
        auto* src = NS::String::string(spec.c_str(), NS::UTF8StringEncoding);
        detail_host::OwnGuard<MTL::CompileOptions> opts(MTL::CompileOptions::alloc()->init());
        if (!opts) throw std::runtime_error("failed to create Metal compile options");
        // Match the offline `metal -std=metal3.0` build exactly.  In particular this
        // makes float atomics an explicit requirement instead of relying on the SDK's
        // changing default language version.
        opts->setLanguageVersion(MTL::LanguageVersion3_0);
        lib_g = detail_host::OwnGuard<MTL::Library>(
            device_g->newLibrary(src, opts.get(), &error));
        if (!lib_g) {
          throw std::runtime_error(
              detail_host::AppendNsError("failed to compile MSL source", error));
        }

        // Compile a second copy only for the serial reducer. Metal fast math can
        // reassociate Kahan's correction to zero; keeping the precise pipeline separate
        // preserves the fast recurrence kernels and their Phase-2 performance.
        detail_host::OwnGuard<MTL::CompileOptions> precise_opts(
            MTL::CompileOptions::alloc()->init());
        if (!precise_opts) {
          throw std::runtime_error("failed to create precise Metal compile options");
        }
        precise_opts->setLanguageVersion(MTL::LanguageVersion3_0);
        precise_opts->setFastMathEnabled(false);
        error = nullptr;
        precise_lib_g = detail_host::OwnGuard<MTL::Library>(
            device_g->newLibrary(src, precise_opts.get(), &error));
        if (!precise_lib_g) {
          throw std::runtime_error(detail_host::AppendNsError(
              "failed to compile precise MSL reducer", error));
        }
      }
      auto make_pipeline = [&](MTL::Library* library, const char* name) {
        return detail_host::MakePipeline(device_g.get(), library, name);
      };
      pso_g = make_pipeline(lib_g.get(), "shap_first_order");
      simdgroup_pso_g = make_pipeline(lib_g.get(), "shap_first_order_simdgroup");
      output_fill_pso_g = make_pipeline(lib_g.get(), "fill_output_bias");
      partial_pso_g = make_pipeline(lib_g.get(), "shap_partials");
      chunk_reduce_pso_g =
          make_pipeline(precise_lib_g.get(), "reduce_partials_chunks");
      cell_reduce_pso_g =
          make_pipeline(precise_lib_g.get(), "reduce_chunks_serial");
      library_ = std::move(lib_g);
    }
    if (pso_g->threadExecutionWidth() != 32 ||
        simdgroup_pso_g->threadExecutionWidth() != 32) {
      throw std::runtime_error("unexpected SIMD width: " +
                               std::to_string(pso_g->threadExecutionWidth()));
    }
    if (pso_g->maxTotalThreadsPerThreadgroup() < 256 ||
        simdgroup_pso_g->maxTotalThreadsPerThreadgroup() < 256 ||
        output_fill_pso_g->maxTotalThreadsPerThreadgroup() < 256) {
      throw std::runtime_error("device cannot run the default 256-thread threadgroup");
    }
    if (partial_pso_g->threadExecutionWidth() != 32) {
      throw std::runtime_error("unexpected deterministic SIMD width: " +
                               std::to_string(partial_pso_g->threadExecutionWidth()));
    }
    if (partial_pso_g->maxTotalThreadsPerThreadgroup() < 256 ||
        chunk_reduce_pso_g->maxTotalThreadsPerThreadgroup() < 256 ||
        cell_reduce_pso_g->maxTotalThreadsPerThreadgroup() < 256) {
      throw std::runtime_error(
          "device cannot run deterministic kernels with 256-thread threadgroups");
    }

    device_ = device_g.Transfer();  // nothing below can throw
    queue_ = queue_g.Transfer();
    pso_ = pso_g.Transfer();
    simdgroup_pso_ = simdgroup_pso_g.Transfer();
    output_fill_pso_ = output_fill_pso_g.Transfer();
    partial_pso_ = partial_pso_g.Transfer();
    chunk_reduce_pso_ = chunk_reduce_pso_g.Transfer();
    cell_reduce_pso_ = cell_reduce_pso_g.Transfer();
  }

  // Owns raw Metal objects: neither copyable nor movable (hold via unique_ptr).
  Explainer(const Explainer&) = delete;
  Explainer& operator=(const Explainer&) = delete;
  Explainer(Explainer&&) = delete;
  Explainer& operator=(Explainer&&) = delete;

  std::unique_ptr<CompiledModel> Compile(const std::vector<PathElement>& raw_paths,
                                         size_t num_groups, size_t num_cols,
                                         const std::vector<double>& intercepts,
                                         ModelStorageMode storage_mode =
                                             ModelStorageMode::kShared,
                                         Algorithm algorithm = kDefaultAlgorithm,
                                         TreeKernel tree_kernel = TreeKernel::kAuto) {
    // A later mode change remains valid. Models compiled for the other
    // reducers integrate each path separately if switched to atomic mode.
    AccumulationMode mode;
    {
      std::lock_guard<std::mutex> lock(mu_);
      mode = accumulation_mode_;
    }
    return std::make_unique<CompiledModel>(device_, queue_, raw_paths, num_groups, num_cols,
                                           intercepts, storage_mode, algorithm, mode, tree_kernel);
  }

  // phis_out: num_rows * num_groups * (num_cols + 1) floats, fully written (bias +
  // intercept included). A page-aligned phis_out with page-multiple bytes (directly or
  // via phis_capacity_bytes padding) is wrapped zero-copy and written by the GPU; other
  // callers get one copy from the persistent staging buffer. On a throwing call the
  // contents of phis_out are unspecified: a wrapped output may hold partial GPU writes
  // where the staged path used to leave it untouched.
  // Serialized internally (persistent buffers); one Explainer per thread to parallelize.
  // x_capacity_bytes / phis_capacity_bytes (optional): the caller's actual allocation
  // sizes when they extend past the logical element counts. bytesNoCopy needs a
  // page-multiple length, so page-padded allocations let arbitrary shapes qualify.
  MTL::Device* device() const { return device_; }

  ExplainTimings Explain(const CompiledModel& model, const float* X, size_t num_rows,
                         float* phis_out, size_t x_capacity_bytes = 0,
                         size_t phis_capacity_bytes = 0,
                         MTL::Buffer* prebound_out_buf = nullptr) {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t threads_per_tg = threads_per_threadgroup_;
    const AccumulationMode accumulation = accumulation_mode_;
    const size_t atomic_tile_rows_requested = atomic_tile_rows_;
    const size_t deterministic_scratch_budget = deterministic_scratch_budget_bytes_;
    namespace chr = std::chrono;
    const auto t0 = chr::steady_clock::now();
    ExplainTimings t;

    const size_t num_cols = model.num_cols(), num_groups = model.num_groups();
    detail_host::CheckU32(num_rows, "num_rows");
    const size_t phis_len = detail_host::CheckedMul(
        detail_host::CheckedMul(num_rows, num_groups, "phis"), num_cols + 1, "phis");
    const size_t phis_bytes = detail_host::CheckedMul(phis_len, sizeof(float), "phis bytes");
    if (num_rows == 0) {
      t.total_s = chr::duration<double>(chr::steady_clock::now() - t0).count();
      return t;  // nothing to write
    }
    // Clamp to the whole call, never to an individual tile. This preserves
    // the dispatch geometry and gives the shader a stable bank size.
    const uint32_t requested = rows_per_simdgroup_ ? rows_per_simdgroup_
                                                   : model.DefaultRowsPerSimdgroup(accumulation);
    const uint32_t rows_per_sg = std::min(requested, static_cast<uint32_t>(num_rows));
    if (!X || !phis_out) throw std::invalid_argument("null input/output pointer");

    // Bias + intercept prefill is required in every mode.
    auto fill_bias = [&](float* phis) {
      std::memset(phis, 0, phis_bytes);
      for (size_t row = 0; row < num_rows; row++) {
        for (size_t gr = 0; gr < num_groups; gr++) {
          phis[IndexPhi(row, num_groups, gr, num_cols, num_cols)] =
              static_cast<float>(model.bias()[gr]);
        }
      }
    };

    if (model.deterministic_num_partials() == 0) {
      // Empty and root-only models have no features to attribute in any mode.
      fill_bias(phis_out);
      t.total_s = chr::duration<double>(chr::steady_clock::now() - t0).count();
      return t;
    }

    detail_host::ScopedPool pool;  // scope all autoreleased command objects

    // ---- Row tiles ----
    const bool tile_atomic = accumulation == AccumulationMode::kAtomic;
    size_t tile_rows = num_rows;
    if (tile_atomic && atomic_tile_rows_requested != 0) {
      tile_rows = std::min(atomic_tile_rows_requested, num_rows);
    }
    const auto selected = model.SelectTreeKernel(tile_rows);
    const auto* compact = tile_atomic && selected == TreeKernel::kCompact
                              ? model.compact_tree_program() : nullptr;
    const auto* fused = tile_atomic && selected == TreeKernel::kFused ? model.tree_program() : nullptr;
    const bool trees = compact || fused;
    t.tree_kernel = trees ? TreeKernelName(selected) : "pathwise";
    bool host_transpose = false;
    uint32_t tree_max_r = 1u;
    if (fused) {
      tile_rows = std::min(tile_rows, MaxTreeTileRows(*fused));
      // The two transposing passes cost more to schedule on the GPU than a small batch
      // takes on the CPU. They also access X and phis_out directly.
      host_transpose = tile_rows == num_rows && num_rows <= kHostTransposeWords &&
                       PreparedTreeRows(num_rows, tile_rows) *
                                   (fused->num_features + fused->num_cells) +
                               phis_len <= kHostTransposeWords;
    } else if (compact) {
      tile_rows = std::min(tile_rows, MaxTreeTileRows(*compact));
      tree_max_r = MaxTreeR(*compact, tile_rows);
      const size_t prep_blocks = PreparedTreeBlocks(tile_rows, tile_rows, tree_max_r);
      const size_t prep_rows = prep_blocks * TreeBlockWidth(tile_rows);
      // Account for per-feature cut binary search and optional t0 lookup on CPU so tiny
      // and small-feature batches skip GPU prepare/finish barriers while large workloads
      // use all GPU cores.
      const size_t cpu_work =
          prep_rows * (size_t{compact->num_features} * 6 +
                       size_t{compact->num_cells} * (compact->has_t0 ? 4 : 1)) +
          phis_len;
      host_transpose = tile_rows == num_rows && cpu_work <= kCompactHostWords;
    }

    // ---- X buffer: zero-copy when eligible, else persistent staging copy ----
    const size_t x_bytes = detail_host::CheckedMul(
        detail_host::CheckedMul(num_rows, num_cols, "X"), sizeof(float), "X bytes");
    const auto tu0 = chr::steady_clock::now();
    MTL::Buffer* x_wrapped = nullptr;
    const size_t page = static_cast<size_t>(getpagesize());
    // Aliased caller buffers: with both zero-copy wraps active, the GPU output prefill
    // would clobber X while the kernels still read it. The staged paths never had this
    // hazard (X was copied out first), so preserve that contract by forcing X through
    // staging whenever the logical ranges intersect; the output wrap stays safe because
    // the GPU then reads only the staged copy.
    const uintptr_t x_lo = reinterpret_cast<uintptr_t>(X);
    const uintptr_t out_lo = reinterpret_cast<uintptr_t>(phis_out);
    const bool xy_overlap =
        x_lo < out_lo + phis_bytes && out_lo < x_lo + x_bytes;
    const bool host_reads_x = host_transpose && !xy_overlap;
    size_t wrap_bytes = 0;
    if (!host_reads_x && !xy_overlap && (reinterpret_cast<uintptr_t>(X) % page) == 0) {
      if (x_bytes % page == 0) {
        wrap_bytes = x_bytes;
      } else if (x_capacity_bytes >= x_bytes) {
        // A page-padded caller allocation admits a page-multiple wrap length that stays
        // inside the allocation; the kernels only ever read the leading x_bytes.
        const size_t padded = ((x_bytes + page - 1) / page) * page;
        if (padded <= x_capacity_bytes) wrap_bytes = padded;
      }
    }
    if (wrap_bytes != 0) {
      x_wrapped = device_->newBuffer(const_cast<float*>(X), wrap_bytes,
                                     MTL::ResourceStorageModeShared,
                                     nullptr /*no deallocator*/);
      t.x_zero_copy = (x_wrapped != nullptr);
    }
    detail_host::OwnGuard<MTL::Buffer> x_guard(x_wrapped);  // released on all exits
    MTL::Buffer* x_buf = x_wrapped;
    if (host_reads_x) {
      t.x_zero_copy = true;
    } else if (!x_buf) {
      EnsureCapacity(&x_staging_, x_bytes);
      std::memcpy(x_staging_->contents(), X, x_bytes);
      x_buf = x_staging_;
    }
    t.upload_s = chr::duration<double>(chr::steady_clock::now() - tu0).count();

    // ---- Output buffer: wrap the caller's page-aligned allocation zero-copy, else
    // the persistent staging buffer. The zeros + bias prefill runs on the GPU
    // (fill_output_bias) except for small atomic quadrature outputs and
    // outputs beyond the fill kernel's 32-bit grid. The tree program writes the whole
    // output in its last pass instead. ----
    MTL::Buffer* phis_wrapped = nullptr;
    MTL::Buffer* out_buf = nullptr;
    const bool use_prebound_out = !host_transpose && prebound_out_buf &&
                                  prebound_out_buf->contents() == phis_out &&
                                  prebound_out_buf->length() >= phis_bytes;
    if (use_prebound_out) {
      out_buf = prebound_out_buf;
      t.output_zero_copy = true;
    } else if (!host_transpose && (reinterpret_cast<uintptr_t>(phis_out) % page) == 0) {
      size_t phis_wrap_bytes = 0;
      if (phis_bytes % page == 0) {
        phis_wrap_bytes = phis_bytes;
      } else if (phis_capacity_bytes >= phis_bytes) {
        const size_t padded = ((phis_bytes + page - 1) / page) * page;
        if (padded <= phis_capacity_bytes) phis_wrap_bytes = padded;
      }
      if (phis_wrap_bytes != 0) {
        phis_wrapped = device_->newBuffer(phis_out, phis_wrap_bytes,
                                          MTL::ResourceStorageModeShared,
                                          nullptr /*no deallocator*/);
        t.output_zero_copy = (phis_wrapped != nullptr);
        out_buf = phis_wrapped;
      }
    }
    detail_host::OwnGuard<MTL::Buffer> phis_guard(phis_wrapped);  // released on all exits
    if (host_transpose) {
      t.output_zero_copy = true;
    } else if (!out_buf) {
      EnsureCapacity(&phis_buf_, phis_bytes);
      out_buf = phis_buf_;
    }
    // A tiny shared output is cheaper to initialize here than to dispatch a
    // separate fill kernel and barrier. Aliased inputs have already been staged.
    const bool small_output = model.quadrature_points() && accumulation == AccumulationMode::kAtomic
                              && phis_bytes <= 16 * 1024;
    const bool gpu_prefill =
        !trees && !small_output && phis_len <= std::numeric_limits<uint32_t>::max();
    if (!trees && !gpu_prefill) fill_bias(static_cast<float*>(out_buf->contents()));

    // ---- Dispatch geometry: every throwing check runs BEFORE the encoder opens ----
    // A throw while a command encoder is open must not unwind: the autorelease pool
    // would release the un-ended encoder and Metal aborts the whole process instead of
    // surfacing the exception. Tiling math, 32-bit dispatch validation, and scratch
    // allocation therefore all happen here; EndEncodingGuard below keeps any future
    // encoding-window throw fail-safe.
    constexpr uint64_t kMaxGridThreads =
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1;
    const uint64_t simdgroups_per_tg = threads_per_tg / 32;
    auto threadgroup_count = [&](size_t rows) {
      const uint64_t banks = (rows + rows_per_sg - 1) / rows_per_sg;
      const uint64_t simdgroups = static_cast<uint64_t>(model.num_bins()) * banks;
      const uint64_t groups =
          (simdgroups + simdgroups_per_tg - 1) / simdgroups_per_tg;
      // Include padded SIMD-groups in the last threadgroup: their grid positions are
      // visible to the shader before its early return and must not wrap uint32.
      if (groups > kMaxGridThreads / threads_per_tg) {
        throw std::invalid_argument("dispatch exceeds 32-bit grid coordinates");
      }
      return groups;
    };

    const bool deterministic = accumulation == AccumulationMode::kDeterministic;
    auto* contribution_pso = trees ? nullptr : ContributionPipeline(model, accumulation);
    size_t det_partials = 0, det_active_cells = 0, det_chunks = 0;
    if (!deterministic) {
      if (tile_atomic) {
        t.atomic_tile_rows = tile_rows;
        t.atomic_tiles = (num_rows + tile_rows - 1) / tile_rows;
      }
      if (fused) PrepareTreePipelines(*fused, tile_rows, host_transpose);
      if (compact) PrepareTreePipelines(*compact, tile_rows, host_transpose);
    } else {
      det_partials = model.deterministic_num_partials();
      det_active_cells = model.deterministic_num_active_cells();
      det_chunks = model.deterministic_num_chunks();
      if (det_partials == 0 || det_active_cells == 0 || det_chunks == 0 ||
          !model.deterministic_slots() || !model.deterministic_cells() ||
          !model.deterministic_chunks()) {
        throw std::runtime_error("compiled model is missing deterministic metadata");
      }
      // bytes_per_row covers the partial slots plus the stage-A chunk sums; the chunk
      // count is the widest per-row reduction dispatch and therefore the 32-bit cap.
      const size_t bytes_per_row = model.deterministic_scratch_bytes_per_row();
      tile_rows = DeterministicTileRows(
          num_rows, bytes_per_row, det_chunks, model.num_bins(), rows_per_sg,
          threads_per_tg, deterministic_scratch_budget,
          static_cast<size_t>(device_->maxBufferLength()));
      const size_t partials_bytes = detail_host::CheckedMul(
          detail_host::CheckedMul(tile_rows, det_partials, "deterministic partials"),
          sizeof(float), "deterministic partials bytes");
      const size_t chunk_sum_bytes = detail_host::CheckedMul(
          detail_host::CheckedMul(tile_rows, det_chunks, "deterministic chunk sums"),
          sizeof(float), "deterministic chunk-sum bytes");
      // The budget is a strict RETAINED cap across both scratch buffers. They grow
      // independently, so switching model shapes could otherwise retain more than the
      // budget even though each active tile fits (e.g. a partials-heavy model followed
      // by a chunks-heavy one): drop both first whenever the prospective retained total
      // would exceed the cap — the fresh pair is within budget by DeterministicTileRows.
      const size_t retained_partials =
          deterministic_partials_buf_ ? deterministic_partials_buf_->length() : 0;
      const size_t retained_chunks =
          deterministic_chunk_sums_buf_ ? deterministic_chunk_sums_buf_->length() : 0;
      if (std::max(retained_partials, partials_bytes) +
              std::max(retained_chunks, chunk_sum_bytes) >
          deterministic_scratch_budget) {
        if (deterministic_partials_buf_) {
          deterministic_partials_buf_->release();
          deterministic_partials_buf_ = nullptr;
        }
        if (deterministic_chunk_sums_buf_) {
          deterministic_chunk_sums_buf_->release();
          deterministic_chunk_sums_buf_ = nullptr;
        }
      }
      EnsureCapacity(&deterministic_partials_buf_, partials_bytes,
                     MTL::ResourceStorageModePrivate);
      EnsureCapacity(&deterministic_chunk_sums_buf_, chunk_sum_bytes,
                     MTL::ResourceStorageModePrivate);
      t.deterministic_scratch_bytes = partials_bytes + chunk_sum_bytes;
      t.deterministic_scratch_capacity_bytes =
          deterministic_partials_buf_->length() +
          deterministic_chunk_sums_buf_->length();
      t.deterministic_tile_rows = tile_rows;
      t.deterministic_tiles = (num_rows + tile_rows - 1) / tile_rows;
    }
    // The first tile is the largest and the dispatch bound is monotone in rows, so this
    // one check rejects oversized workloads for every tile (deterministic tiles are
    // additionally pre-bounded by DeterministicTileRows' own 32-bit limits).
    if (!trees) {
      (void)threadgroup_count(tile_rows);
    } else {
      const size_t scratch_bytes = compact
          ? TreeScratchBytes(*compact, tile_rows, tree_max_r)
          : detail_host::CheckedMul(ScratchTreeRows(tile_rows) * sizeof(float),
                                    size_t{fused->num_features} + fused->num_cells, "tree scratch");
      if (host_transpose) {
        EnsureCapacity(&tree_scratch_shared_, scratch_bytes, MTL::ResourceStorageModeShared);
        const auto tk = chr::steady_clock::now();
        const auto* input = host_reads_x ? X : static_cast<const float*>(x_buf->contents());
        if (compact) {
          PrepareTreeRows(*compact, num_cols, num_rows, tree_max_r, input);
        } else {
          PrepareTreeRows(*fused, num_cols, num_rows, input);
        }
        t.upload_s += chr::duration<double>(chr::steady_clock::now() - tk).count();
      } else {
        EnsureCapacity(&tree_scratch_priv_, scratch_bytes, MTL::ResourceStorageModePrivate);
      }
    }

    // ---- Encode + dispatch (no throw sites while the encoder is open) ----
    const auto te0 = chr::steady_clock::now();
    MTL::CommandBuffer* cmd = queue_->commandBufferWithUnretainedReferences();
    if (!cmd) throw std::runtime_error("failed to create command buffer");
    // The batches of a tree program are independent. EncodeCompactTrees() sets the barriers.
    MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder(
        trees ? MTL::DispatchTypeConcurrent : MTL::DispatchTypeSerial);
    if (!enc) throw std::runtime_error("failed to create compute encoder");
    detail_host::EndEncodingGuard encoding(enc);

    if (gpu_prefill) {
      // Zeros + per-group bias, written by the GPU into whichever buffer the main
      // kernels target; the barrier orders it before their first output access.
      OutputFillParams fill_params{static_cast<uint32_t>(num_rows),
                                   static_cast<uint32_t>(num_groups),
                                   static_cast<uint32_t>(num_cols)};
      enc->setComputePipelineState(output_fill_pso_);
      enc->setBuffer(out_buf, 0, 0);
      enc->setBuffer(model.bias_buffer(), 0, 1);
      enc->setBytes(&fill_params, sizeof(fill_params), 2);
      enc->dispatchThreads(MTL::Size::Make(phis_len, 1, 1),
                           MTL::Size::Make(threads_per_tg, 1, 1));
      enc->memoryBarrier(MTL::BarrierScopeBuffers);
    }

    if (trees) {
      auto* input = host_transpose ? nullptr : x_buf;
      auto* scratch = host_transpose ? tree_scratch_shared_ : tree_scratch_priv_;
      if (compact) {
        EncodeCompactTrees(enc, model, input, out_buf, scratch, num_rows, tile_rows, tree_max_r);
      } else {
        EncodeTrees(enc, model, input, out_buf, scratch, num_rows, tile_rows);
      }
    } else if (!deterministic) {
      enc->setComputePipelineState(contribution_pso);
      enc->setBuffer(x_buf, 0, 0);
      enc->setBuffer(model.elements(), 0, 1);
      enc->setBuffer(model.segments(), 0, 2);
      enc->setBuffer(out_buf, 0, 3);
      for (size_t row_offset = 0; row_offset < num_rows; row_offset += tile_rows) {
        const size_t rows = std::min(tile_rows, num_rows - row_offset);
        KernelParams params{static_cast<uint32_t>(rows),
                            static_cast<uint32_t>(row_offset),
                            static_cast<uint32_t>(num_cols),
                            static_cast<uint32_t>(num_groups),
                            static_cast<uint32_t>(model.num_bins()), rows_per_sg};
        enc->setBytes(&params, sizeof(params), 4);
        enc->dispatchThreadgroups(MTL::Size::Make(threadgroup_count(rows), 1, 1),
                                  MTL::Size::Make(threads_per_tg, 1, 1));
      }
    } else {
      size_t row_offset = 0;
      while (row_offset < num_rows) {
        const size_t rows = std::min(tile_rows, num_rows - row_offset);
        DeterministicKernelParams params{
            static_cast<uint32_t>(rows), static_cast<uint32_t>(row_offset),
            static_cast<uint32_t>(num_cols), static_cast<uint32_t>(num_groups),
            static_cast<uint32_t>(model.num_bins()), rows_per_sg,
            static_cast<uint32_t>(det_partials),
            static_cast<uint32_t>(det_active_cells),
            static_cast<uint32_t>(det_chunks)};

        enc->setComputePipelineState(contribution_pso);
        enc->setBuffer(x_buf, 0, 0);
        enc->setBuffer(model.elements(), 0, 1);
        enc->setBuffer(model.segments(), 0, 2);
        enc->setBuffer(model.deterministic_slots(), 0, 3);
        enc->setBuffer(deterministic_partials_buf_, 0, 4);
        enc->setBytes(&params, sizeof(params), 5);
        enc->dispatchThreadgroups(MTL::Size::Make(threadgroup_count(rows), 1, 1),
                                  MTL::Size::Make(threads_per_tg, 1, 1));
        enc->memoryBarrier(MTL::BarrierScopeBuffers);

        // Stage A: one thread per (row, chunk) — partials in, chunk sums out.
        // Cannot wrap: DeterministicTileRows capped tile_rows at UINT32_MAX / chunks.
        enc->setComputePipelineState(chunk_reduce_pso_);
        enc->setBuffer(deterministic_partials_buf_, 0, 0);
        enc->setBuffer(model.deterministic_chunks(), 0, 1);
        enc->setBuffer(deterministic_chunk_sums_buf_, 0, 2);
        enc->setBytes(&params, sizeof(params), 3);
        enc->dispatchThreads(MTL::Size::Make(rows * det_chunks, 1, 1),
                             MTL::Size::Make(threads_per_tg, 1, 1));
        enc->memoryBarrier(MTL::BarrierScopeBuffers);

        // Stage B: one thread per (row, cell) — fixed-order combine of chunk sums.
        enc->setComputePipelineState(cell_reduce_pso_);
        enc->setBuffer(deterministic_chunk_sums_buf_, 0, 0);
        enc->setBuffer(model.deterministic_cells(), 0, 1);
        enc->setBuffer(out_buf, 0, 2);
        enc->setBytes(&params, sizeof(params), 3);
        enc->dispatchThreads(MTL::Size::Make(rows * det_active_cells, 1, 1),
                             MTL::Size::Make(threads_per_tg, 1, 1));
        row_offset += rows;
        if (row_offset < num_rows) {
          enc->memoryBarrier(MTL::BarrierScopeBuffers);  // scratch reuse by next tile
        }
      }
    }
    encoding.End();
    cmd->commit();
    t.encode_s = chr::duration<double>(chr::steady_clock::now() - te0).count();

    cmd->waitUntilCompleted();
    if (cmd->status() == MTL::CommandBufferStatusError) {
      throw std::runtime_error(
          detail_host::AppendNsError("GPU execution failed", cmd->error()));
    }
    t.gpu_s = cmd->GPUEndTime() - cmd->GPUStartTime();
    t.dispatched = true;

    if (host_transpose) {
      if (compact) {
        FinishTreeRows(*compact, model.bias(), num_cols, num_rows, tree_max_r, phis_out);
      } else {
        FinishTreeRows(*fused, model.bias(), num_cols, num_rows, phis_out);
      }
    } else if (!t.output_zero_copy) {
      std::memcpy(phis_out, phis_buf_->contents(), phis_bytes);
    }

    t.total_s = chr::duration<double>(chr::steady_clock::now() - t0).count();
    return t;
  }

  void set_rows_per_simdgroup(uint32_t v) {
    if (v == 0) throw std::invalid_argument("rows_per_simdgroup must be > 0");
    std::lock_guard<std::mutex> lock(mu_);  // cannot race a running Explain
    rows_per_simdgroup_ = v;
  }

  void set_threads_per_threadgroup(uint32_t v) {
    if (v != 32 && v != 64 && v != 128 && v != 256) {
      throw std::invalid_argument(
          "threads_per_threadgroup must be one of 32, 64, 128, 256");
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (v > pso_->maxTotalThreadsPerThreadgroup()) {
      throw std::invalid_argument("threads_per_threadgroup exceeds pipeline maximum");
    }
    threads_per_threadgroup_ = v;
  }

  void set_accumulation_mode(AccumulationMode mode) {
    if (mode != AccumulationMode::kAtomic && mode != AccumulationMode::kSimdgroup &&
        mode != AccumulationMode::kDeterministic) {
      throw std::invalid_argument("invalid accumulation mode");
    }
    std::lock_guard<std::mutex> lock(mu_);
    accumulation_mode_ = mode;
  }

  // Zero retains the original single-dispatch behavior. A positive value splits atomic
  // accumulation into disjoint row dispatches in one command buffer. SIMD-group and
  // deterministic modes keep their independent dispatch policies.
  void set_atomic_tile_rows(size_t rows) {
    detail_host::CheckU32(rows, "atomic_tile_rows");
    std::lock_guard<std::mutex> lock(mu_);
    atomic_tile_rows_ = rows;
  }

  size_t atomic_tile_rows() const {
    std::lock_guard<std::mutex> lock(mu_);
    return atomic_tile_rows_;
  }

  void set_deterministic_scratch_budget_bytes(size_t bytes) {
    if (bytes == 0) {
      throw std::invalid_argument("deterministic scratch budget must be > 0 bytes");
    }
    std::lock_guard<std::mutex> lock(mu_);
    // The budget is a strict retained-buffer cap, not merely an active-range cap. The
    // partials and stage-A chunk-sum buffers count against it together.
    const size_t retained =
        (deterministic_partials_buf_ ? deterministic_partials_buf_->length() : 0) +
        (deterministic_chunk_sums_buf_ ? deterministic_chunk_sums_buf_->length() : 0);
    if (retained > bytes) {
      if (deterministic_partials_buf_) {
        deterministic_partials_buf_->release();
        deterministic_partials_buf_ = nullptr;
      }
      if (deterministic_chunk_sums_buf_) {
        deterministic_chunk_sums_buf_->release();
        deterministic_chunk_sums_buf_ = nullptr;
      }
    }
    deterministic_scratch_budget_bytes_ = bytes;
  }

  size_t deterministic_scratch_budget_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return deterministic_scratch_budget_bytes_;
  }

  size_t deterministic_scratch_capacity_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return (deterministic_partials_buf_ ? deterministic_partials_buf_->length() : 0) +
           (deterministic_chunk_sums_buf_ ? deterministic_chunk_sums_buf_->length()
                                          : 0);
  }

  // Release the persistent staging/output/scratch buffers retained across Explain
  // calls. They regrow on demand, so this only matters after an unusually large batch
  // whose peak allocation a long-lived explainer should not keep resident.
  void TrimPersistentBuffers() {
    std::lock_guard<std::mutex> lock(mu_);
    auto drop = [](MTL::Buffer** buffer) {
      if (*buffer) {
        (*buffer)->release();
        *buffer = nullptr;
      }
    };
    drop(&x_staging_);
    drop(&tree_scratch_shared_);
    drop(&tree_scratch_priv_);
    drop(&phis_buf_);
    drop(&deterministic_partials_buf_);
    drop(&deterministic_chunk_sums_buf_);
  }

  ~Explainer() {
    if (x_staging_) x_staging_->release();
    if (tree_scratch_shared_) tree_scratch_shared_->release();
    if (tree_scratch_priv_) tree_scratch_priv_->release();
    if (phis_buf_) phis_buf_->release();
    if (deterministic_partials_buf_) deterministic_partials_buf_->release();
    if (deterministic_chunk_sums_buf_) deterministic_chunk_sums_buf_->release();
    if (cell_reduce_pso_) cell_reduce_pso_->release();
    if (chunk_reduce_pso_) chunk_reduce_pso_->release();
    if (partial_pso_) partial_pso_->release();
    if (output_fill_pso_) output_fill_pso_->release();
    if (simdgroup_pso_) simdgroup_pso_->release();
    if (pso_) pso_->release();
    if (queue_) queue_->release();
    if (device_) device_->release();
  }

 private:
  // Called under mu_ before encoding. Existing custom kernels and metallibs need
  // the new entry points only if the caller actually selects quadrature.
  MTL::ComputePipelineState* ContributionPipeline(const CompiledModel& model,
                                                   AccumulationMode mode) {
    if (!model.quadrature_points()) {
      if (mode == AccumulationMode::kDeterministic) return partial_pso_;
      return mode == AccumulationMode::kSimdgroup ? simdgroup_pso_ : pso_;
    }
    constexpr const char* names[] = {"quadrature_first_order",
                                    "quadrature_first_order_simdgroup",
                                    "quadrature_partials"};
    const auto idx = static_cast<size_t>(mode);
    auto& pipeline = quadrature_pipelines_[idx];
    if (!pipeline) {
      auto p = detail_host::MakePipeline(device_, library_.get(), names[idx]);
      if (p->threadExecutionWidth() != kBinLimit || p->maxTotalThreadsPerThreadgroup() < 256) {
        throw std::runtime_error("unsupported Metal thread geometry for quadrature");
      }
      pipeline = std::move(p);
    }
    return pipeline.get();
  }

  // ---- Fused tree program. The passes are described in shaders/treeshap.metal. ----

  // Keys and sums of one tile should stay in the GPU's last-level cache.
  static constexpr size_t kTreeScratchBytes = size_t{24} * 1024 * 1024;
  // Largest scratch plus output, in floats, that the CPU transposes.
  static constexpr size_t kHostTransposeWords = size_t{32} * 1024;

  // Low orders process two rows per lane if a tile has enough of them. This depends on the
  // largest tile of a call, so that a short last tile uses the same arithmetic.
  static unsigned TreeRowsPerLane(const tree_program::Batch& batch, size_t tile_rows) {
    return batch.order <= 4 && tile_rows > tree_program::kRowBlock ? 2 : 1;
  }

  static size_t TreeBlockWidth(size_t tile_rows) {
    return std::min<size_t>(tile_rows, tree_program::kRowBlock);
  }

  static size_t ScratchTreeRows(size_t tile_rows) {
    constexpr size_t block = tree_program::kRowBlock;
    return tile_rows <= block ? tile_rows : (tile_rows + 2 * block - 1) / (2 * block) * (2 * block);
  }

  // Rows of the scratch buffer that the lanes may touch in a tile of `rows` rows. A lane
  // with one row skips the padding, but one with two reads the keys of both.
  static size_t PreparedTreeRows(size_t rows, size_t tile_rows) {
    constexpr size_t block = tree_program::kRowBlock;
    return tile_rows <= block ? rows : (rows + 2 * block - 1) / (2 * block) * (2 * block);
  }

  static size_t MaxTreeTileRows(const TreeProgramBuffers& trees) {
    constexpr size_t unit = 2 * tree_program::kRowBlock;
    const size_t row_bytes = (size_t{trees.num_features} + trees.num_cells) * sizeof(float);
    size_t rows = kTreeScratchBytes / row_bytes;
    for (const auto& batch : trees.batches) {  // keep thread positions within 32 bits
      rows = std::min<size_t>(rows, std::numeric_limits<uint32_t>::max() / batch.num_pieces);
    }
    return std::max(rows / unit * unit, unit);
  }

  MTL::ComputePipelineState* TreePipeline(const tree_program::Batch& batch, size_t tile_rows) {
    const unsigned rows_per_lane = TreeRowsPerLane(batch, tile_rows);
    const auto* order = std::find(std::begin(tree_program::kOrders),
                                  std::end(tree_program::kOrders), batch.order);
    auto& pipeline =
        tree_pipelines_[rows_per_lane - 1][order - std::begin(tree_program::kOrders)];
    if (!pipeline) {
      const std::string name = "quadrature_trees_q" + std::to_string(batch.order) + "x" +
                               std::to_string(rows_per_lane);
      auto p = detail_host::MakePipeline(device_, library_.get(), name.c_str());
      if (p->threadExecutionWidth() != tree_program::kRowBlock) {
        throw std::runtime_error("unsupported Metal thread geometry for quadrature");
      }
      pipeline = std::move(p);
    }
    return pipeline.get();
  }

  // Creates everything that EncodeTrees() needs, because that function must not throw.
  void PrepareTreePipelines(const TreeProgramBuffers& trees, size_t tile_rows,
                            bool host_transpose) {
    for (const auto& batch : trees.batches) (void)TreePipeline(batch, tile_rows);
    if (host_transpose || finish_trees_pso_) return;
    prepare_trees_pso_ = detail_host::MakePipeline(device_, library_.get(), "prepare_tree_rows");
    finish_trees_pso_ = detail_host::MakePipeline(device_, library_.get(), "finish_tree_rows");
  }

  void EncodeTrees(MTL::ComputeCommandEncoder* enc, const CompiledModel& model, MTL::Buffer* x,
                   MTL::Buffer* phis, MTL::Buffer* scratch, size_t num_rows, size_t tile_rows) {
    const TreeProgramBuffers& trees = *model.tree_program();
    const size_t sums_offset = ScratchTreeRows(tile_rows) * trees.num_features * sizeof(float);
    const size_t row_cells = model.num_groups() * (model.num_cols() + 1);
    auto transpose = [&](size_t rows, size_t columns) {
      const size_t width = std::min<size_t>(rows, tree_program::kRowBlock);
      enc->dispatchThreads(MTL::Size::Make(rows, columns, 1),
                           MTL::Size::Make(width, 256 / width, 1));
    };
    for (size_t row_offset = 0; row_offset < num_rows; row_offset += tile_rows) {
      const size_t rows = std::min(tile_rows, num_rows - row_offset);
      TreeKernelParams params{static_cast<uint32_t>(rows),
                              static_cast<uint32_t>(row_offset),
                              static_cast<uint32_t>(model.num_cols()),
                              static_cast<uint32_t>(model.num_groups()),
                              trees.num_features, trees.num_cells, 0, 0,
                              static_cast<uint32_t>(TreeBlockWidth(tile_rows))};
      if (x) {
        if (row_offset) enc->memoryBarrier(MTL::BarrierScopeBuffers);  // scratch reuse
        enc->setComputePipelineState(prepare_trees_pso_.get());
        enc->setBuffer(x, 0, 0);
        enc->setBuffer(trees.features.get(), 0, 1);
        enc->setBuffer(scratch, 0, 2);
        enc->setBuffer(scratch, sums_offset, 3);
        enc->setBytes(&params, sizeof(params), 4);
        transpose(PreparedTreeRows(rows, tile_rows),
                  size_t{trees.num_features} + trees.num_cells);
        enc->memoryBarrier(MTL::BarrierScopeBuffers);
      }

      enc->setBuffer(scratch, 0, 0);
      enc->setBuffer(trees.stream.get(), 0, 1);
      enc->setBuffer(trees.tables.get(), 0, 2);
      enc->setBuffer(trees.pieces.get(), 0, 3);
      enc->setBuffer(scratch, sums_offset, 4);
      for (const auto& batch : trees.batches) {
        const size_t block = tree_program::kRowBlock * TreeRowsPerLane(batch, tile_rows);
        params.first_piece = batch.first_piece;
        params.num_blocks = static_cast<uint32_t>((rows + block - 1) / block);
        enc->setComputePipelineState(TreePipeline(batch, tile_rows));
        enc->setBytes(&params, sizeof(params), 5);
        enc->setBytes(batch.weights, sizeof(batch.weights), 6);
        enc->dispatchThreadgroups(
            MTL::Size::Make(size_t{batch.num_pieces} * params.num_blocks, 1, 1),
            MTL::Size::Make(tree_program::kRowBlock, 1, 1));
      }

      if (x) {
        enc->memoryBarrier(MTL::BarrierScopeBuffers);
        enc->setComputePipelineState(finish_trees_pso_.get());
        enc->setBuffer(scratch, sums_offset, 0);
        enc->setBuffer(trees.cells.get(), 0, 1);
        enc->setBuffer(model.bias_buffer(), 0, 2);
        enc->setBuffer(phis, 0, 3);
        enc->setBytes(&params, sizeof(params), 4);
        transpose(rows, row_cells);
      }
    }
  }

  // CPU versions of prepare_tree_rows and finish_tree_rows for a single tile.
  void PrepareTreeRows(const TreeProgramBuffers& trees, size_t num_cols, size_t num_rows,
                       const float* X) {
    const size_t width = TreeBlockWidth(num_rows);
    const auto* features = static_cast<const uint32_t*>(trees.features->contents());
    auto* keys = static_cast<int32_t*>(tree_scratch_shared_->contents());
    auto* sums = reinterpret_cast<float*>(keys) + ScratchTreeRows(num_rows) * trees.num_features;
    const size_t rows = PreparedTreeRows(num_rows, num_rows);
    for (size_t block = 0; block < rows; block += width) {
      const size_t lanes = std::min(width, rows - block);
      for (size_t f = 0; f < trees.num_features; ++f, keys += width) {
        for (size_t lane = 0; lane < lanes; ++lane) {
          const size_t row = block + lane;
          keys[lane] = row < num_rows ? tree_program::FeatureKey(X[row * num_cols + features[f]])
                                      : tree_program::kMissingKey;
        }
      }
      for (size_t c = 0; c < trees.num_cells; ++c, sums += width) {
        std::fill_n(sums, lanes, 0.0f);
      }
    }
  }

  void FinishTreeRows(const TreeProgramBuffers& trees, const std::vector<double>& bias,
                      size_t num_cols, size_t num_rows, float* phis) const {
    const size_t width = TreeBlockWidth(num_rows);
    const auto* cells = static_cast<const int32_t*>(trees.cells->contents());
    const float* sums = static_cast<const float*>(tree_scratch_shared_->contents()) +
                        ScratchTreeRows(num_rows) * trees.num_features;
    for (size_t row = 0; row < num_rows; ++row) {
      const float* block = sums + row / width * width * trees.num_cells + row % width;
      const int32_t* cell = cells;
      for (double group_bias : bias) {
        for (size_t f = 0; f < num_cols; ++f, ++cell) {
          *phis++ = *cell < 0 ? 0.0f : block[static_cast<size_t>(*cell) * width];
        }
        *phis++ = static_cast<float>(group_bias);
        ++cell;
      }
    }
  }

  // ---- Fast fused tree program. The passes are described in shaders/treeshap.metal. ----

  // Keys (ushort2) and sums (float) of one tile fit in the GPU's last-level cache.
  static constexpr size_t kCompactScratchBytes = size_t{40} * 1024 * 1024;
  // Weighted CPU prepare/finish budget for skipping GPU prepare/finish barriers.
  static constexpr size_t kCompactHostWords = size_t{24} * 1024;

  static uint32_t TreeRowsPerLane(const fast_tree_program::Batch& batch, size_t tile_rows) {
    if (tile_rows <= tree_program::kRowBlock) return 1u;
    if (tile_rows <= 2 * tree_program::kRowBlock) {
      return std::min<uint32_t>(batch.rows_per_lane, 2u);
    }
    return batch.rows_per_lane;
  }

  static uint32_t MaxTreeR(const CompactTreeProgramBuffers& trees, size_t tile_rows) {
    uint32_t r = 1u;
    for (const auto& b : trees.batches) r = std::max(r, TreeRowsPerLane(b, tile_rows));
    return r;
  }

  static size_t PreparedTreeBlocks(size_t rows, size_t tile_rows, uint32_t max_r) {
    if (tile_rows <= tree_program::kRowBlock) return 1;
    const size_t align = std::max<size_t>(2, max_r);
    const size_t raw = (rows + tree_program::kRowBlock - 1) / tree_program::kRowBlock;
    return ((raw + align - 1) / align) * align;
  }

  static size_t KeyPairsCount(size_t scratch_blocks) {
    return scratch_blocks <= 1 ? 1 : scratch_blocks / 2;
  }

  static size_t TreeSumsOffset(const CompactTreeProgramBuffers& trees, size_t tile_rows, uint32_t max_r) {
    const size_t width = TreeBlockWidth(tile_rows);
    const size_t blocks = PreparedTreeBlocks(tile_rows, tile_rows, max_r);
    const size_t keys_bytes = detail_host::CheckedMul(
        detail_host::CheckedMul(KeyPairsCount(blocks), trees.num_features, "tree keys"),
        width * sizeof(uint32_t), "tree keys bytes");
    return (keys_bytes + 255) & ~size_t{255};
  }

  static size_t TreeScratchBytes(const CompactTreeProgramBuffers& trees, size_t tile_rows,
                                 uint32_t max_r) {
    const size_t width = TreeBlockWidth(tile_rows);
    const size_t blocks = PreparedTreeBlocks(tile_rows, tile_rows, max_r);
    const size_t sums_offset = TreeSumsOffset(trees, tile_rows, max_r);
    const size_t sums_bytes = detail_host::CheckedMul(
        detail_host::CheckedMul(blocks, trees.num_cells, "tree sums"),
        width * sizeof(float), "tree sums bytes");
    return sums_offset + sums_bytes;
  }

  static size_t MaxTreeTileRows(const CompactTreeProgramBuffers& trees) {
    constexpr size_t unit = 4 * tree_program::kRowBlock;
    const size_t row_bytes =
        std::max<size_t>(1, size_t{trees.num_features} * 2 + size_t{trees.num_cells} * 4);
    size_t rows = kCompactScratchBytes / row_bytes;
    for (const auto& batch : trees.batches) {  // keep thread positions within 32 bits
      rows = std::min<size_t>(rows, std::numeric_limits<uint32_t>::max() / batch.num_pieces);
    }
    return std::max((rows / unit) * unit, unit);
  }

  MTL::ComputePipelineState* FastTreePipeline(const fast_tree_program::Batch& batch,
                                              size_t tile_rows) {
    using fast_tree_program::PipelineKind;
    const uint32_t r = TreeRowsPerLane(batch, tile_rows);
    const uint32_t kind_bits = static_cast<uint32_t>(batch.kind);
    const uint32_t key = kind_bits | (batch.order << 2) | (r << 7) |
                         (batch.has_pairs ? (1u << 11) : 0u) | (batch.use_cb ? (1u << 12) : 0u);
    auto& pipeline = fast_tree_psos_[key];
    if (!pipeline) {
      detail_host::OwnGuard<MTL::FunctionConstantValues> fcv(
          MTL::FunctionConstantValues::alloc()->init());
      if (!fcv) throw std::runtime_error("failed to create Metal function constant values");
      const uint32_t q = batch.order;
      fcv->setConstantValue(&q, MTL::DataTypeUInt, NS::UInteger(0));
      fcv->setConstantValue(&r, MTL::DataTypeUInt, NS::UInteger(1));
      const char* fn = "quad_trees_gen";
      if (batch.kind == PipelineKind::kOpenH3) {
        fn = "quad_trees_oh3";
      } else if (batch.kind == PipelineKind::kHybridOH3B3) {
        fn = "quad_trees_hyb";
      } else {
        const bool use_pair = batch.has_pairs;
        const bool use_cb = batch.use_cb;
        fcv->setConstantValue(&use_pair, MTL::DataTypeBool, NS::UInteger(3));
        fcv->setConstantValue(&use_cb, MTL::DataTypeBool, NS::UInteger(4));
      }
      auto p = detail_host::MakeSpecializedPipeline(device_, library_.get(), fn, fcv.get());
      if (p->threadExecutionWidth() != tree_program::kRowBlock) {
        throw std::runtime_error("unsupported Metal thread geometry for quadrature");
      }
      pipeline = std::move(p);
    }
    return pipeline.get();
  }

  // Creates everything that EncodeCompactTrees() needs, because that function must not throw.
  void PrepareTreePipelines(const CompactTreeProgramBuffers& trees, size_t tile_rows,
                            bool host_transpose) {
    for (const auto& batch : trees.batches) (void)FastTreePipeline(batch, tile_rows);
    if (host_transpose) return;
    const size_t t0_idx = trees.has_t0 ? 1 : 0;
    const bool use_tiled = tile_rows > tree_program::kRowBlock && trees.num_features >= 64;
    if (use_tiled) {
      if (!prepare_quad_keys_tiled_pso_) {
        prepare_quad_keys_tiled_pso_ =
            detail_host::MakePipeline(device_, library_.get(), "prepare_quad_keys_tiled_v2");
      }
      if (!prepare_quad_sums_pso_[t0_idx]) {
        detail_host::OwnGuard<MTL::FunctionConstantValues> fcv(
            MTL::FunctionConstantValues::alloc()->init());
        if (!fcv) throw std::runtime_error("failed to create Metal function constant values");
        const bool has_t0 = trees.has_t0;
        fcv->setConstantValue(&has_t0, MTL::DataTypeBool, NS::UInteger(2));
        prepare_quad_sums_pso_[t0_idx] = detail_host::MakeSpecializedPipeline(
            device_, library_.get(), "prepare_quad_sums_v2", fcv.get());
      }
    } else if (!prepare_quad_pso_[t0_idx]) {
      detail_host::OwnGuard<MTL::FunctionConstantValues> fcv(
          MTL::FunctionConstantValues::alloc()->init());
      if (!fcv) throw std::runtime_error("failed to create Metal function constant values");
      const bool has_t0 = trees.has_t0;
      fcv->setConstantValue(&has_t0, MTL::DataTypeBool, NS::UInteger(2));
      prepare_quad_pso_[t0_idx] = detail_host::MakeSpecializedPipeline(
          device_, library_.get(), "prepare_quad_v2", fcv.get());
    }
    if (!finish_quad_pso_) {
      finish_quad_pso_ = detail_host::MakePipeline(device_, library_.get(), "finish_quad_v2");
    }
  }

  void EncodeCompactTrees(MTL::ComputeCommandEncoder* enc, const CompiledModel& model, MTL::Buffer* x,
                   MTL::Buffer* phis, MTL::Buffer* scratch, size_t num_rows, size_t tile_rows,
                   uint32_t max_r) {
    const CompactTreeProgramBuffers& trees = *model.compact_tree_program();
    const size_t width = TreeBlockWidth(tile_rows);
    const size_t sums_offset = TreeSumsOffset(trees, tile_rows, max_r);
    const size_t row_cells = model.num_groups() * (model.num_cols() + 1);
    const size_t t0_idx = trees.has_t0 ? 1 : 0;
    const bool use_tiled = tile_rows > tree_program::kRowBlock && trees.num_features >= 64;

    for (size_t row_offset = 0; row_offset < num_rows; row_offset += tile_rows) {
      const size_t rows = std::min(tile_rows, num_rows - row_offset);
      const size_t cur_blocks = PreparedTreeBlocks(rows, tile_rows, max_r);
      const size_t cur_pairs = KeyPairsCount(cur_blocks);
      FastTreeKernelParams params{
          static_cast<uint32_t>(rows),
          static_cast<uint32_t>(row_offset),
          static_cast<uint32_t>(model.num_cols()),
          static_cast<uint32_t>(model.num_groups()),
          trees.num_features,
          trees.num_cells,
          0u,
          0u,
          0u,
          static_cast<uint32_t>(width),
          static_cast<uint32_t>(cur_blocks),
      };

      if (x) {
        if (row_offset) enc->memoryBarrier(MTL::BarrierScopeBuffers);  // scratch reuse
        if (use_tiled) {
          enc->setComputePipelineState(prepare_quad_keys_tiled_pso_.get());
          enc->setBuffer(x, 0, 0);
          enc->setBuffer(trees.features.get(), 0, 1);
          enc->setBuffer(trees.feat_cuts_meta.get(), 0, 2);
          enc->setBuffer(trees.all_cuts.get(), 0, 3);
          enc->setBuffer(scratch, 0, 4);
          enc->setBytes(&params, sizeof(params), 5);
          enc->dispatchThreadgroups(
              MTL::Size::Make(cur_pairs, (size_t{trees.num_features} + 31) / 32, 1),
              MTL::Size::Make(32, 8, 1));

          enc->setComputePipelineState(prepare_quad_sums_pso_[t0_idx].get());
          enc->setBuffer(x, 0, 0);
          enc->setBuffer(trees.features.get(), 0, 1);
          enc->setBuffer(scratch, sums_offset, 2);
          enc->setBuffer(trees.t0_meta.get(), 0, 3);
          enc->setBuffer(trees.t0_cuts.get(), 0, 4);
          enc->setBuffer(trees.t0_vals.get(), 0, 5);
          enc->setBytes(&params, sizeof(params), 6);
          enc->dispatchThreads(MTL::Size::Make(cur_pairs * tree_program::kRowBlock,
                                               trees.num_cells, 1),
                               MTL::Size::Make(32, 8, 1));
        } else {
          enc->setComputePipelineState(prepare_quad_pso_[t0_idx].get());
          enc->setBuffer(x, 0, 0);
          enc->setBuffer(trees.features.get(), 0, 1);
          enc->setBuffer(trees.feat_cuts_meta.get(), 0, 2);
          enc->setBuffer(trees.all_cuts.get(), 0, 3);
          enc->setBuffer(scratch, 0, 4);
          enc->setBuffer(scratch, sums_offset, 5);
          enc->setBuffer(trees.t0_meta.get(), 0, 6);
          enc->setBuffer(trees.t0_cuts.get(), 0, 7);
          enc->setBuffer(trees.t0_vals.get(), 0, 8);
          enc->setBytes(&params, sizeof(params), 9);
          const size_t x_threads = cur_blocks <= 1 ? width : cur_pairs * tree_program::kRowBlock;
          const size_t tg_x = std::min<size_t>(x_threads, tree_program::kRowBlock);
          enc->dispatchThreads(
              MTL::Size::Make(x_threads, size_t{trees.num_features} + trees.num_cells, 1),
              MTL::Size::Make(tg_x, 256 / tg_x, 1));
        }
        enc->memoryBarrier(MTL::BarrierScopeBuffers);
      }

      enc->setBuffer(scratch, 0, 0);
      enc->setBuffer(trees.stream.get(), 0, 1);
      enc->setBuffer(trees.tables.get(), 0, 2);
      enc->setBuffer(trees.pieces.get(), 0, 3);
      enc->setBuffer(scratch, sums_offset, 4);
      for (const auto& batch : trees.batches) {
        const uint32_t r = TreeRowsPerLane(batch, tile_rows);
        const size_t block_rows = size_t{tree_program::kRowBlock} * r;
        params.first_piece = batch.first_piece;
        params.num_blocks = static_cast<uint32_t>((rows + block_rows - 1) / block_rows);
        params.num_pieces = batch.num_pieces;
        const size_t total_groups = size_t{batch.num_pieces} * params.num_blocks;
        const size_t sgs_per_tg = total_groups <= 160 ? 1 : 4;
        enc->setComputePipelineState(FastTreePipeline(batch, tile_rows));
        enc->setBytes(&params, sizeof(params), 5);
        enc->setBytes(&batch.qc, sizeof(fast_tree_program::QConst), 6);
        enc->dispatchThreadgroups(
            MTL::Size::Make((total_groups + sgs_per_tg - 1) / sgs_per_tg, 1, 1),
            MTL::Size::Make(sgs_per_tg * tree_program::kRowBlock, 1, 1));
      }

      if (x) {
        enc->memoryBarrier(MTL::BarrierScopeBuffers);
        enc->setComputePipelineState(finish_quad_pso_.get());
        enc->setBuffer(scratch, sums_offset, 0);
        enc->setBuffer(trees.cells.get(), 0, 1);
        enc->setBuffer(model.bias_buffer(), 0, 2);
        enc->setBuffer(phis, 0, 3);
        enc->setBytes(&params, sizeof(params), 4);
        enc->dispatchThreadgroups(
            MTL::Size::Make((row_cells + 31) / 32, (rows + 31) / 32, 1),
            MTL::Size::Make(32, 8, 1));
      }
    }
  }

  // CPU versions of prepare_quad_v2 and finish_quad_v2 for a single small tile.
  void PrepareTreeRows(const CompactTreeProgramBuffers& trees, size_t num_cols, size_t num_rows,
                       uint32_t max_r, const float* X) {
    const size_t width = TreeBlockWidth(num_rows);
    const size_t scratch_blocks = PreparedTreeBlocks(num_rows, num_rows, max_r);
    const size_t key_pairs = KeyPairsCount(scratch_blocks);
    const size_t nf = trees.num_features;
    const size_t nc = trees.num_cells;
    const size_t sums_offset = TreeSumsOffset(trees, num_rows, max_r);

    auto* base_ptr = static_cast<uint8_t*>(tree_scratch_shared_->contents());
    auto* keys2 = reinterpret_cast<uint16_t*>(base_ptr);
    auto* sums = reinterpret_cast<float*>(base_ptr + sums_offset);

    const uint32_t* features = trees.host_features.data();
    const uint32_t* fcm = trees.host_feat_cuts_meta.data();
    const int32_t* all_cuts = trees.host_all_cuts.data();

    for (size_t pb = 0; pb < key_pairs; ++pb) {
      const size_t b0 = pb * 2;
      const size_t b1 = b0 + 1;
      const bool has_b1 = b1 < scratch_blocks;
      const size_t r0_base = b0 * tree_program::kRowBlock;
      const size_t r1_base = b1 * tree_program::kRowBlock;
      for (size_t lf = 0; lf < nf; ++lf) {
        const uint32_t col = features[lf];
        const int32_t* cuts = all_cuts + fcm[2 * lf];
        const uint32_t n_cuts = fcm[2 * lf + 1];
        uint16_t* dst = keys2 + (pb * nf + lf) * width * 2;
        for (size_t lane = 0; lane < width; ++lane) {
          const size_t row0 = r0_base + lane;
          const size_t row1 = r1_base + lane;
          dst[2 * lane] =
              row0 < num_rows
                  ? fast_tree_program::QuantizeFeature(X[row0 * num_cols + col], cuts, n_cuts)
                  : uint16_t{0};
          dst[2 * lane + 1] =
              (has_b1 && row1 < num_rows)
                  ? fast_tree_program::QuantizeFeature(X[row1 * num_cols + col], cuts, n_cuts)
                  : uint16_t{0};
        }
      }
    }

    std::memset(sums, 0, scratch_blocks * nc * width * sizeof(float));
    if (trees.has_t0) {
      const uint32_t* t0m = trees.host_t0_meta.data();
      const uint32_t* t0c = trees.host_t0_cuts.data();
      const float* t0v = trees.host_t0_vals.data();
      for (size_t c = 0; c < nc; ++c) {
        const uint32_t lf = t0m[4 * c];
        if (lf == 0xFFFFFFFFu) continue;
        const uint32_t col = features[lf];
        const uint32_t* cuts = t0c + t0m[4 * c + 1];
        const uint32_t n_cuts = t0m[4 * c + 2];
        const uint32_t vb = t0m[4 * c + 3];
        for (size_t blk = 0; blk < scratch_blocks; ++blk) {
          const size_t r_base = blk * tree_program::kRowBlock;
          float* dst = sums + (blk * nc + c) * width;
          for (size_t lane = 0; lane < width; ++lane) {
            const size_t row = r_base + lane;
            if (row < num_rows) {
              dst[lane] =
                  fast_tree_program::EvalT0Value(X[row * num_cols + col], cuts, n_cuts, t0v, vb);
            }
          }
        }
      }
    }
  }

  void FinishTreeRows(const CompactTreeProgramBuffers& trees, const std::vector<double>& bias,
                      size_t num_cols, size_t num_rows, uint32_t max_r, float* phis) const {
    const size_t width = TreeBlockWidth(num_rows);
    const size_t sums_offset = TreeSumsOffset(trees, num_rows, max_r);
    const float* sums = reinterpret_cast<const float*>(
        static_cast<const uint8_t*>(tree_scratch_shared_->contents()) + sums_offset);
    const int32_t* cells = trees.host_cells.data();
    for (size_t row = 0; row < num_rows; ++row) {
      const float* block = sums + (row / width) * width * trees.num_cells + (row % width);
      const int32_t* cell = cells;
      for (double group_bias : bias) {
        for (size_t f = 0; f < num_cols; ++f, ++cell) {
          *phis++ = *cell < 0 ? 0.0f : block[static_cast<size_t>(*cell) * width];
        }
        *phis++ = static_cast<float>(group_bias);
        ++cell;
      }
    }
  }

  void EnsureCapacity(MTL::Buffer** buf, size_t bytes,
                      MTL::ResourceOptions options = MTL::ResourceStorageModeShared) {
    if (*buf && (*buf)->length() >= bytes) return;
    // Allocate first so a failed growth leaves the previous reusable buffer intact.
    detail_host::OwnGuard<MTL::Buffer> replacement(
        device_->newBuffer(bytes, options));
    if (!replacement) throw std::runtime_error("buffer allocation failed");
    if (*buf) (*buf)->release();
    *buf = replacement.Transfer();
  }

  MTL::Device* device_ = nullptr;
  MTL::CommandQueue* queue_ = nullptr;
  detail_host::OwnGuard<MTL::Library> library_;
  detail_host::OwnGuard<MTL::ComputePipelineState> quadrature_pipelines_[3];
  detail_host::OwnGuard<MTL::ComputePipelineState> prepare_trees_pso_, finish_trees_pso_;
  // By rows per lane and position in tree_program::kOrders.
  detail_host::OwnGuard<MTL::ComputePipelineState> tree_pipelines_[2][std::size(tree_program::kOrders)];
  detail_host::OwnGuard<MTL::ComputePipelineState> prepare_quad_pso_[2];
  detail_host::OwnGuard<MTL::ComputePipelineState> prepare_quad_keys_tiled_pso_;
  detail_host::OwnGuard<MTL::ComputePipelineState> prepare_quad_sums_pso_[2];
  detail_host::OwnGuard<MTL::ComputePipelineState> finish_quad_pso_;
  std::unordered_map<uint32_t, detail_host::OwnGuard<MTL::ComputePipelineState>> fast_tree_psos_;
  MTL::ComputePipelineState* pso_ = nullptr;
  MTL::ComputePipelineState* simdgroup_pso_ = nullptr;
  MTL::ComputePipelineState* output_fill_pso_ = nullptr;
  MTL::ComputePipelineState* partial_pso_ = nullptr;
  MTL::ComputePipelineState* chunk_reduce_pso_ = nullptr;
  MTL::ComputePipelineState* cell_reduce_pso_ = nullptr;
  MTL::Buffer* x_staging_ = nullptr;  // persistent, grown as needed
  MTL::Buffer* phis_buf_ = nullptr;   // persistent, grown as needed
  MTL::Buffer* tree_scratch_shared_ = nullptr;  // CPU+GPU keys2 & sums for small tiles
  MTL::Buffer* tree_scratch_priv_ = nullptr;    // GPU-private keys2 & sums for large tiles
  MTL::Buffer* deterministic_partials_buf_ = nullptr;
  MTL::Buffer* deterministic_chunk_sums_buf_ = nullptr;
  // M4 Max Phase-2 tuning selected 256 for large ensembles; callers can retune.
  uint32_t rows_per_simdgroup_ = 0;  // model default until the caller overrides it
  uint32_t threads_per_threadgroup_ = 256;
  AccumulationMode accumulation_mode_ = AccumulationMode::kAtomic;
  size_t atomic_tile_rows_ = 0;  // 0 = full batch in one dispatch
  size_t deterministic_scratch_budget_bytes_ =
      kDefaultDeterministicScratchBudgetBytes;
  mutable std::mutex mu_;
};

}  // namespace metal_treeshap

#endif  // __APPLE__
