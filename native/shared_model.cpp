#include "shared_model.h"

#include "ve_api.h"

#include <algorithm>
#include <filesystem>
#include <unordered_map>
#include <utility>

namespace ve {
namespace {

struct ContextHandle {
  std::shared_ptr<SharedModel> shared;
};

std::mutex g_registry_mutex;
std::unordered_map<std::string, std::weak_ptr<SharedModel>> g_registry;
uint64_t g_next_id = 1;
constexpr size_t kMaxQueuedWork = 64;

std::string canonicalizePath(const std::string& raw_path) {
  std::filesystem::path path(raw_path);

  std::error_code error;
  auto canonical = std::filesystem::weakly_canonical(path, error);
  if (!error) {
    return canonical.string();
  }

  error.clear();
  auto absolute = std::filesystem::absolute(path, error);
  if (!error) {
    return absolute.lexically_normal().string();
  }

  return path.lexically_normal().string();
}

bool hasMatchingConfiguration(
    const SharedModel& shared,
    const ModelConfig& requested) {
  const auto& engine = shared.engine();
  const int effective_context_size =
      requested.n_ctx > 0 ? requested.n_ctx : 2048;
  const int effective_output_dim = requested.out_dim > 0
      ? std::min(requested.out_dim, engine.modelEmbeddingDim())
      : engine.modelEmbeddingDim();

  return engine.outputDim() == effective_output_dim &&
         engine.contextSize() == effective_context_size &&
         engine.poolingType() == requested.pooling_type &&
         engine.normalize() == requested.normalize;
}

}  // namespace

SharedModel::SharedModel(
    uint64_t id,
    std::string canonical_path,
    std::unique_ptr<LlamaEmbeddingEngine> engine)
    : id_(id),
      canonical_path_(std::move(canonical_path)),
      engine_(std::move(engine)) {}

std::shared_ptr<SharedModel> SharedModel::create(
    uint64_t id,
    const ModelConfig& config,
    int* error_code) {
  auto engine = LlamaEmbeddingEngine::create(config, error_code);
  if (!engine) {
    return nullptr;
  }

  auto shared = std::shared_ptr<SharedModel>(
      new SharedModel(id, config.model_path, std::move(engine)));
  try {
    auto* worker_target = shared.get();
    shared->worker_ =
        std::thread([worker_target]() { worker_target->runWorkerLoop(); });
  } catch (...) {
    if (error_code != nullptr) *error_code = VE_ERR_NATIVE;
    return nullptr;
  }

  if (error_code != nullptr) *error_code = VE_OK;
  return shared;
}

SharedModel::~SharedModel() {
  {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    worker_stopping_ = true;
  }
  worker_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

EnqueueResult SharedModel::enqueue(std::function<void()> work) {
  {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    if (worker_stopping_) {
      return EnqueueResult::stopping;
    }
    if (work_queue_.size() >= kMaxQueuedWork) {
      return EnqueueResult::queueFull;
    }
    work_queue_.push_back(std::move(work));
  }
  worker_cv_.notify_one();
  return EnqueueResult::accepted;
}

bool SharedModel::isWorkerThread() const {
  return worker_.joinable() && worker_.get_id() == std::this_thread::get_id();
}

void SharedModel::runWorkerLoop() {
  for (;;) {
    std::function<void()> work;
    {
      std::unique_lock<std::mutex> lock(worker_mutex_);
      worker_cv_.wait(lock, [this]() {
        return worker_stopping_ || !work_queue_.empty();
      });
      if (worker_stopping_ && work_queue_.empty()) {
        break;
      }
      work = std::move(work_queue_.front());
      work_queue_.pop_front();
    }
    work();
  }
}

void* openSharedModel(const ModelConfig& config, int* error_code) {
  if (error_code != nullptr) *error_code = VE_ERR_NATIVE;
  if (config.model_path.empty()) {
    if (error_code != nullptr) *error_code = VE_ERR_NULL_ARG;
    return nullptr;
  }

  const std::string canonical_path = canonicalizePath(config.model_path);
  ModelConfig canonical_config = config;
  canonical_config.model_path = canonical_path;
  std::shared_ptr<SharedModel> shared;

  std::lock_guard<std::mutex> lock(g_registry_mutex);
  auto existing = g_registry.find(canonical_path);
  if (existing != g_registry.end()) {
    shared = existing->second.lock();
    if (!shared) {
      g_registry.erase(existing);
    }
  }

  if (shared) {
    if (!hasMatchingConfiguration(*shared, canonical_config)) {
      if (error_code != nullptr) *error_code = VE_ERR_CONFIG_MISMATCH;
      return nullptr;
    }
  } else {
    shared = SharedModel::create(g_next_id++, canonical_config, error_code);
    if (!shared) {
      return nullptr;
    }
    g_registry[canonical_path] = shared;
  }

  auto* handle = new ContextHandle();
  handle->shared = std::move(shared);
  if (error_code != nullptr) *error_code = VE_OK;
  return handle;
}

int closeSharedModelHandle(void* handle) {
  if (handle == nullptr) {
    return VE_ERR_NULL_ARG;
  }
  auto* typed_handle = static_cast<ContextHandle*>(handle);
  auto shared = std::move(typed_handle->shared);
  delete typed_handle;

  if (shared && shared.use_count() == 1 && shared->isWorkerThread()) {
    // The worker cannot destroy its own std::thread. Transfer the final owner to
    // a reaper thread, which blocks in the destructor until this callback exits.
    auto* deferred = new std::shared_ptr<SharedModel>(std::move(shared));
    try {
      std::thread([deferred]() { delete deferred; }).detach();
    } catch (...) {
      // Leaking on thread-creation failure is safer than terminating the process
      // by running the destructor on the worker itself.
      return VE_ERR_NATIVE;
    }
  }
  return VE_OK;
}

std::shared_ptr<SharedModel> getSharedModel(void* handle) {
  if (handle == nullptr) {
    return {};
  }
  return static_cast<ContextHandle*>(handle)->shared;
}

uint64_t sharedModelRegistrySize() {
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  uint64_t count = 0;
  for (auto entry = g_registry.begin(); entry != g_registry.end();) {
    if (entry->second.expired()) {
      entry = g_registry.erase(entry);
    } else {
      ++count;
      ++entry;
    }
  }
  return count;
}

}  // namespace ve
