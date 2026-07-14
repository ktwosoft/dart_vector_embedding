#ifndef DART_VECTOR_EMBEDDING_SHARED_MODEL_H_
#define DART_VECTOR_EMBEDDING_SHARED_MODEL_H_

#include "llama_embedding_engine.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace ve {

enum class EnqueueResult {
  accepted,
  queueFull,
  stopping,
};

class SharedModel {
 public:
  static std::shared_ptr<SharedModel> create(
      uint64_t id,
      const ModelConfig& config,
      int* error_code);

  ~SharedModel();

  SharedModel(const SharedModel&) = delete;
  SharedModel& operator=(const SharedModel&) = delete;

  // Jobs may reference this model but must not retain its shared ownership.
  EnqueueResult enqueue(std::function<void()> work);

  uint64_t id() const { return id_; }
  bool isWorkerThread() const;
  const std::string& canonical_path() const { return canonical_path_; }
  LlamaEmbeddingEngine& engine() { return *engine_; }
  const LlamaEmbeddingEngine& engine() const { return *engine_; }

 private:
  SharedModel(
      uint64_t id,
      std::string canonical_path,
      std::unique_ptr<LlamaEmbeddingEngine> engine);

  void runWorkerLoop();

  uint64_t id_;
  std::string canonical_path_;
  std::unique_ptr<LlamaEmbeddingEngine> engine_;

  std::mutex worker_mutex_;
  std::condition_variable worker_cv_;
  std::deque<std::function<void()>> work_queue_;
  bool worker_stopping_ = false;
  std::thread worker_;
};

void* openSharedModel(const ModelConfig& config, int* error_code);
int closeSharedModelHandle(void* handle);
std::shared_ptr<SharedModel> getSharedModel(void* handle);
uint64_t sharedModelRegistrySize();

}  // namespace ve

#endif  // DART_VECTOR_EMBEDDING_SHARED_MODEL_H_
