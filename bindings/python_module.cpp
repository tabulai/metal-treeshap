#if !defined(__APPLE__)
#error "MetalTreeShap Python bindings require macOS"
#endif

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include "../src/metal_host.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <unistd.h>  // getpid, getpagesize

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
using namespace metal_treeshap;

namespace {

template <typename T>
using Input1D =
    nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Matrix =
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Output =
    nb::ndarray<nb::numpy, float, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

size_t CheckedMul(size_t a, size_t b, const char* what) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
    throw std::overflow_error(std::string(what) + " size overflows");
  }
  return a * b;
}

AccumulationMode ParseAccumulation(const std::string& value) {
  if (value == "atomic") return AccumulationMode::kAtomic;
  if (value == "simdgroup") return AccumulationMode::kSimdgroup;
  if (value == "deterministic") return AccumulationMode::kDeterministic;
  throw std::invalid_argument(
      "accumulation must be 'atomic', 'simdgroup', or 'deterministic'");
}

ModelStorageMode ParseStorage(const std::string& value) {
  if (value == "shared") return ModelStorageMode::kShared;
  if (value == "private") return ModelStorageMode::kPrivate;
  throw std::invalid_argument("model_storage must be 'shared' or 'private'");
}

// A NumPy owner's capsule returns its shared Metal buffer to this pool only
// after the last view is gone. Bound total idle storage, including wide multiclass batches.
struct OutputPool {
  static constexpr size_t kMaxSlots = 2;
  static constexpr size_t kMaxIdleBytes = size_t{320} * 1024 * 1024;

  std::mutex mu;
  MTL::Buffer* slots[kMaxSlots] = {nullptr, nullptr};
  size_t count = 0;
  bool alive = true;

  MTL::Buffer* Acquire(MTL::Device* device, size_t padded) {
    if (padded <= kMaxIdleBytes) {
      const size_t max_acceptable = std::max(padded * 4, size_t{256} * 1024);
      std::lock_guard<std::mutex> lock(mu);
      size_t best = kMaxSlots;
      for (size_t i = 0; i < count; ++i) {
        const size_t cap = slots[i]->length();
        if (cap >= padded && cap <= max_acceptable) {
          if (best == kMaxSlots || cap < slots[best]->length()) best = i;
        }
      }
      if (best < kMaxSlots) {
        MTL::Buffer* b = slots[best];
        slots[best] = slots[--count];
        slots[count] = nullptr;
        return b;
      }
    }
    MTL::Buffer* b = device->newBuffer(padded, MTL::ResourceStorageModeShared);
    if (!b) throw std::bad_alloc();
    return b;
  }

  void Release(MTL::Buffer* b) noexcept {
    if (!b) return;
    MTL::Buffer* to_free[kMaxSlots];
    size_t n = 0;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!alive || b->length() > kMaxIdleBytes) {
        to_free[n++] = b;
      } else {
        // Keep the latest allocation. Evict older ones until both limits fit.
        size_t bytes = b->length();
        for (size_t i = 0; i < count; ++i) bytes += slots[i]->length();
        while (count == kMaxSlots || bytes > kMaxIdleBytes) {
          to_free[n++] = slots[0];
          bytes -= slots[0]->length();
          slots[0] = slots[--count];
          slots[count] = nullptr;
        }
        slots[count++] = b;
      }
    }
    for (size_t i = 0; i < n; ++i) to_free[i]->release();
  }

  void Trim(bool shutdown = false) noexcept {
    MTL::Buffer* to_free[kMaxSlots] = {};
    size_t n = 0;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (shutdown) alive = false;
      n = count;
      for (size_t i = 0; i < count; ++i) {
        to_free[i] = slots[i];
        slots[i] = nullptr;
      }
      count = 0;
    }
    for (size_t i = 0; i < n; ++i) to_free[i]->release();
  }

  ~OutputPool() { Trim(); }
};

struct OutputCapsulePayload {
  std::shared_ptr<OutputPool> pool;
  MTL::Buffer* buffer = nullptr;

  ~OutputCapsulePayload() {
    if (buffer) pool->Release(buffer);
  }
};

class NativeExplainer {
 public:
  NativeExplainer(Input1D<uint64_t> path_idx, Input1D<int64_t> feature_idx,
                  Input1D<int32_t> group, Input1D<float> lower,
                  Input1D<float> upper, Input1D<uint8_t> is_missing,
                  Input1D<double> zero_fraction, Input1D<float> leaf,
                  size_t num_groups, size_t num_features,
                  Input1D<double> intercepts, const std::string& kernel_spec,
                  bool kernel_is_metallib, const std::string& model_storage,
                  const std::string& algorithm, const std::string& accumulation,
                  const std::string& tree_kernel) {
    const auto method = ParseAlgorithm(algorithm);
    const auto preference = ParseTreeKernel(tree_kernel);
    if (num_groups == 0 || num_features == 0) {
      throw std::invalid_argument("num_groups and num_features must be positive");
    }
    const size_t count = path_idx.shape(0);
    if (feature_idx.shape(0) != count || group.shape(0) != count ||
        lower.shape(0) != count || upper.shape(0) != count ||
        is_missing.shape(0) != count || zero_fraction.shape(0) != count ||
        leaf.shape(0) != count) {
      throw std::invalid_argument("all path columns must have the same length");
    }
    if (intercepts.shape(0) != num_groups) {
      throw std::invalid_argument("intercepts must contain one value per group");
    }

    std::vector<PathElement> paths;
    paths.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const float lo = lower.data()[i], hi = upper.data()[i];
      if (std::isnan(lo) || std::isnan(hi) || lo > hi) {
        throw std::invalid_argument("path split bounds must be non-NaN with lower <= upper");
      }
      if (is_missing.data()[i] > 1) {
        throw std::invalid_argument("is_missing values must be 0 or 1");
      }
      PathElement element;
      element.path_idx = path_idx.data()[i];
      element.feature_idx = feature_idx.data()[i];
      element.group = group.data()[i];
      element.split_condition =
          XgboostSplitCondition(lo, hi, is_missing.data()[i] != 0);
      element.zero_fraction = zero_fraction.data()[i];
      element.v = leaf.data()[i];
      paths.push_back(element);
    }
    std::vector<double> intercept_values(intercepts.data(),
                                         intercepts.data() + num_groups);

    // Everything below is pure C++/Metal work on the host copies made above: shader
    // compilation, preprocessing, and (for private storage) a blocking blit can take
    // seconds on large models and must not stall other Python threads.
    nb::gil_scoped_release release;
    explainer_ = std::make_unique<Explainer>(
        kernel_spec, kernel_is_metallib ? Explainer::LibraryKind::kMetallibFile
                                        : Explainer::LibraryKind::kSourceString);
    explainer_->set_accumulation_mode(ParseAccumulation(accumulation));
    model_ = explainer_->Compile(paths, num_groups, num_features, intercept_values,
                                 ParseStorage(model_storage), method, preference);
    output_pool_ = std::make_shared<OutputPool>();
  }

  ~NativeExplainer() {
    if (output_pool_) output_pool_->Trim(/*shutdown=*/true);
  }

  void Configure(std::optional<uint32_t> rows_per_simdgroup, uint32_t threads_per_threadgroup,
                 const std::string& accumulation, size_t deterministic_scratch_mib,
                 size_t atomic_tile_rows) {
    EnsureSameProcess();
    if (deterministic_scratch_mib == 0) {
      throw std::invalid_argument("deterministic_scratch_mib must be positive");
    }
    const AccumulationMode mode = ParseAccumulation(accumulation);
    const size_t scratch_bytes = CheckedMul(
        deterministic_scratch_mib, size_t{1024 * 1024}, "deterministic scratch");
    nb::gil_scoped_release release;  // the setters wait on the Explain mutex
    explainer_->set_rows_per_simdgroup(
        rows_per_simdgroup.value_or(model_->DefaultRowsPerSimdgroup(mode)));
    explainer_->set_threads_per_threadgroup(threads_per_threadgroup);
    explainer_->set_accumulation_mode(mode);
    explainer_->set_deterministic_scratch_budget_bytes(scratch_bytes);
    explainer_->set_atomic_tile_rows(atomic_tile_rows);
  }

  Output Explain(Matrix matrix, size_t x_capacity_bytes) {
    EnsureSameProcess();
    if (matrix.shape(1) != model_->num_cols()) {
      throw std::invalid_argument("X feature count does not match compiled model");
    }
    if (reinterpret_cast<uintptr_t>(matrix.data()) % alignof(float) != 0) {
      throw std::invalid_argument("X must be aligned for float32 access");
    }
    const size_t rows = matrix.shape(0);
    const size_t length = CheckedMul(
        CheckedMul(rows, model_->num_groups(), "output"), model_->num_cols() + 1,
        "output");
    const size_t bytes = CheckedMul(length, sizeof(float), "output bytes");
    const size_t page = static_cast<size_t>(getpagesize());
    if (bytes > std::numeric_limits<size_t>::max() - page) {
      throw std::overflow_error("output size overflows");
    }
    // The Metal buffer backs both the GPU output and the returned NumPy array.
    const size_t padded = std::max(((bytes + page - 1) / page) * page, page);
    auto payload = std::make_unique<OutputCapsulePayload>();
    payload->pool = output_pool_;
    payload->buffer = output_pool_->Acquire(explainer_->device(), padded);
    MTL::Buffer* out_mtl = payload->buffer;
    float* data = static_cast<float*>(out_mtl->contents());
    nb::capsule owner(payload.get(), [](void* pointer) noexcept {
      delete static_cast<OutputCapsulePayload*>(pointer);
    });
    payload.release();  // owner now manages the buffer even if array creation fails
    Output output(data,
                  {rows, model_->num_groups(), model_->num_cols() + 1}, owner);
    ExplainTimings timings;
    {
      nb::gil_scoped_release release;
      timings = explainer_->Explain(*model_, matrix.data(), rows, data,
                                    x_capacity_bytes, padded, out_mtl);
    }
    last_timings_ = timings;  // GIL held again: concurrent explains serialize here
    has_timings_ = true;
    return output;
  }

  void TrimBuffers() {
    EnsureSameProcess();
    nb::gil_scoped_release release;
    if (output_pool_) output_pool_->Trim();
    explainer_->TrimPersistentBuffers();
  }

  nb::object LastTimings() const {
    if (!has_timings_) return nb::none();
    nb::dict out;
    out["upload_s"] = last_timings_.upload_s;
    out["encode_s"] = last_timings_.encode_s;
    out["gpu_s"] = last_timings_.gpu_s;
    out["total_s"] = last_timings_.total_s;
    out["x_zero_copy"] = last_timings_.x_zero_copy;
    out["output_zero_copy"] = last_timings_.output_zero_copy;
    out["dispatched"] = last_timings_.dispatched;
    out["tree_kernel"] = nb::str(last_timings_.tree_kernel);
    out["deterministic_scratch_bytes"] = last_timings_.deterministic_scratch_bytes;
    out["deterministic_scratch_capacity_bytes"] =
        last_timings_.deterministic_scratch_capacity_bytes;
    out["deterministic_tile_rows"] = last_timings_.deterministic_tile_rows;
    out["deterministic_tiles"] = last_timings_.deterministic_tiles;
    out["atomic_tile_rows"] = last_timings_.atomic_tile_rows;
    out["atomic_tiles"] = last_timings_.atomic_tiles;
    return out;
  }

  size_t num_bins() const { return model_->num_bins(); }
  size_t quadrature_points() const { return model_->quadrature_points(); }
  std::string storage_mode() const {
    return model_->storage_mode() == ModelStorageMode::kPrivate ? "private" : "shared";
  }

 private:
  // Metal state does not survive fork(); using an inherited explainer in the child
  // crashes deep inside the driver. Fail with a catchable error instead.
  void EnsureSameProcess() const {
    if (getpid() != pid_) {
      throw std::runtime_error(
          "MetalTreeExplainer cannot be used in a forked child process; construct a "
          "new explainer there (multiprocessing: use the 'spawn' start method)");
    }
  }

  std::unique_ptr<Explainer> explainer_;
  std::unique_ptr<CompiledModel> model_;
  std::shared_ptr<OutputPool> output_pool_;
  pid_t pid_ = getpid();
  ExplainTimings last_timings_{};
  bool has_timings_ = false;
};

}  // namespace

NB_MODULE(_native, module) {
  module.doc() = "Native MetalTreeShap compiled-model bindings";
  nb::class_<NativeExplainer>(module, "NativeExplainer")
      .def(nb::init<Input1D<uint64_t>, Input1D<int64_t>, Input1D<int32_t>,
                    Input1D<float>, Input1D<float>, Input1D<uint8_t>,
                    Input1D<double>, Input1D<float>, size_t, size_t,
                    Input1D<double>, const std::string&, bool,
                    const std::string&, const std::string&, const std::string&,
                    const std::string&>(),
           "path_idx"_a, "feature_idx"_a, "group"_a, "lower"_a, "upper"_a,
           "is_missing"_a, "zero_fraction"_a, "leaf"_a, "num_groups"_a,
           "num_features"_a, "intercepts"_a, "kernel_spec"_a,
           "kernel_is_metallib"_a, "model_storage"_a,
           "algorithm"_a = AlgorithmName(kDefaultAlgorithm), "accumulation"_a = "atomic",
           "tree_kernel"_a = TreeKernelName(TreeKernel::kAuto))
      .def("configure", &NativeExplainer::Configure,
           "rows_per_simdgroup"_a = nb::none(),
           "threads_per_threadgroup"_a = 256,
           "accumulation"_a = "atomic",
           "deterministic_scratch_mib"_a = 256,
           "atomic_tile_rows"_a = 0)
      .def("explain", &NativeExplainer::Explain, "X"_a.noconvert(),
           "x_capacity_bytes"_a = 0)
      .def("trim_buffers", &NativeExplainer::TrimBuffers)
      .def_prop_ro("last_timings", &NativeExplainer::LastTimings)
      .def_prop_ro("num_bins", &NativeExplainer::num_bins)
      .def_prop_ro("quadrature_points", &NativeExplainer::quadrature_points)
      .def_prop_ro("storage_mode", &NativeExplainer::storage_mode);
}
