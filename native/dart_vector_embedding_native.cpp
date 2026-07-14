#include "ve_api.h"

#include "shared_model.h"

#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr size_t kMaxTextBytes = 1024 * 1024;
constexpr int kMaxBatchSize = 256;
constexpr size_t kMaxBatchTextBytes = 4 * 1024 * 1024;

bool boundedTextLength(const char* text, size_t* length) {
  if (text == nullptr) return false;
  for (size_t i = 0; i <= kMaxTextBytes; ++i) {
    if (text[i] == '\0') {
      if (length != nullptr) *length = i;
      return true;
    }
  }
  return false;
}

bool textWithinLimit(const char* text) {
  return boundedTextLength(text, nullptr);
}

bool checkedFloatCount(size_t item_count, int output_dim, size_t* total) {
  if (output_dim <= 0 || total == nullptr) return false;
  const size_t dimension = static_cast<size_t>(output_dim);
  if (item_count >
      static_cast<size_t>(std::numeric_limits<int32_t>::max()) / dimension) {
    return false;
  }
  *total = item_count * dimension;
  return *total <= std::numeric_limits<size_t>::max() / sizeof(float);
}

std::vector<std::string> copyTexts(const char** texts, int count) {
  std::vector<std::string> copies;
  copies.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    copies.emplace_back(texts[i]);
  }
  return copies;
}

int enqueueError(ve::EnqueueResult result) {
  return result == ve::EnqueueResult::queueFull
      ? VE_ERR_QUEUE_FULL
      : VE_ERR_NATIVE;
}

}  // namespace

extern "C" {

VE_EXPORT int ve_abi_version() { return 2; }

VE_EXPORT void ve_free(void* ptr) { std::free(ptr); }

VE_EXPORT void* ve_open(
    const char* model_path,
    int out_dim,
    int n_ctx,
    int n_threads,
    int pooling_type,
    int normalize,
    int* error_code) {
  if (error_code != nullptr) *error_code = VE_ERR_NATIVE;

  try {
    if (model_path == nullptr || model_path[0] == '\0') {
      if (error_code != nullptr) *error_code = VE_ERR_NULL_ARG;
      return nullptr;
    }
    if (pooling_type < 1 || pooling_type > 3) {
      if (error_code != nullptr) *error_code = VE_ERR_INVALID_ARG;
      return nullptr;
    }

    ve::ModelConfig config;
    config.model_path = model_path;
    config.out_dim = out_dim;
    config.n_ctx = n_ctx;
    config.n_threads = n_threads;
    config.pooling_type = pooling_type;
    config.normalize = normalize != 0;
    return ve::openSharedModel(config, error_code);
  } catch (...) {
    if (error_code != nullptr) *error_code = VE_ERR_NATIVE;
    return nullptr;
  }
}

VE_EXPORT int ve_open_async(
    const char* model_path,
    int out_dim,
    int n_ctx,
    int n_threads,
    int pooling_type,
    int normalize,
    VeAsyncOpenCallback callback) {
  try {
    if (callback == nullptr || model_path == nullptr ||
        model_path[0] == '\0') {
      return VE_ERR_NULL_ARG;
    }

    const std::string model_path_copy(model_path);
    std::thread([=]() {
      try {
        int error_code = VE_ERR_NATIVE;
        void* handle = ve_open(
            model_path_copy.c_str(),
            out_dim,
            n_ctx,
            n_threads,
            pooling_type,
            normalize,
            &error_code);

        int resolved_output_dim = 0;
        if (handle != nullptr && error_code == VE_OK) {
          auto shared = ve::getSharedModel(handle);
          resolved_output_dim = shared ? shared->engine().outputDim() : 0;
        }

        callback(
            error_code,
            reinterpret_cast<intptr_t>(handle),
            resolved_output_dim);
      } catch (...) {
        callback(VE_ERR_NATIVE, 0, 0);
      }
    }).detach();
  } catch (...) {
    return VE_ERR_NATIVE;
  }
  return VE_OK;
}

VE_EXPORT int ve_close(void* handle) {
  try {
    return ve::closeSharedModelHandle(handle);
  } catch (...) {
    return VE_ERR_NATIVE;
  }
}

VE_EXPORT int ve_close_async(void* handle, VeAsyncStatusCallback callback) {
  if (callback == nullptr || handle == nullptr) {
    return VE_ERR_NULL_ARG;
  }

  try {
    std::thread([handle, callback]() { callback(ve_close(handle)); }).detach();
  } catch (...) {
    return VE_ERR_NATIVE;
  }
  return VE_OK;
}

VE_EXPORT int ve_embed_async(
    void* handle,
    const char* text,
    VeAsyncEmbeddingCallback callback) {
  try {
    auto shared = ve::getSharedModel(handle);
    if (!shared || text == nullptr || callback == nullptr) {
      return VE_ERR_NULL_ARG;
    }
    if (!textWithinLimit(text)) return VE_ERR_INVALID_ARG;

    const std::string text_copy(text);
    auto* target = shared.get();
    const auto enqueue_result = shared->enqueue(
        [target, text_copy, callback]() {
          float* output = nullptr;
          try {
            const int output_dim = target->engine().outputDim();
            output = static_cast<float*>(
                std::malloc(static_cast<size_t>(output_dim) * sizeof(float)));
            if (output == nullptr) {
              callback(VE_ERR_NATIVE, 0, 0);
              return;
            }

            const int status = target->engine().embed(text_copy, output);
            if (status != VE_OK) {
              std::free(output);
              callback(status, 0, 0);
              return;
            }

            callback(
                VE_OK,
                reinterpret_cast<intptr_t>(output),
                output_dim);
          } catch (...) {
            std::free(output);
            callback(VE_ERR_NATIVE, 0, 0);
          }
        });
    if (enqueue_result != ve::EnqueueResult::accepted) {
      return enqueueError(enqueue_result);
    }
    return VE_OK;
  } catch (...) {
    return VE_ERR_NATIVE;
  }
}

VE_EXPORT int ve_embed_batch_async(
    void* handle,
    const char** texts,
    int n,
    VeAsyncEmbeddingCallback callback) {
  try {
    auto shared = ve::getSharedModel(handle);
    if (!shared || texts == nullptr || callback == nullptr) {
      return VE_ERR_NULL_ARG;
    }
    if (n <= 0 || n > kMaxBatchSize) {
      return VE_ERR_INVALID_ARG;
    }
    size_t total_text_bytes = 0;
    for (int i = 0; i < n; ++i) {
      if (texts[i] == nullptr) {
        return VE_ERR_NULL_ARG;
      }
      size_t text_bytes = 0;
      if (!boundedTextLength(texts[i], &text_bytes) ||
          text_bytes > kMaxBatchTextBytes - total_text_bytes) {
        return VE_ERR_INVALID_ARG;
      }
      total_text_bytes += text_bytes;
    }

    size_t total_floats = 0;
    if (!checkedFloatCount(
            static_cast<size_t>(n),
            shared->engine().outputDim(),
            &total_floats)) {
      return VE_ERR_INVALID_ARG;
    }
    auto text_copies = copyTexts(texts, n);
    auto* target = shared.get();
    const auto enqueue_result = shared->enqueue(
        [target,
         text_copies = std::move(text_copies),
         total_floats,
         callback]() {
          float* output = nullptr;
          try {
            output = static_cast<float*>(
                std::malloc(total_floats * sizeof(float)));
            if (output == nullptr) {
              callback(VE_ERR_NATIVE, 0, 0);
              return;
            }

            const int status = target->engine().embedBatch(text_copies, output);
            if (status != VE_OK) {
              std::free(output);
              callback(status, 0, 0);
              return;
            }

            callback(
                VE_OK,
                reinterpret_cast<intptr_t>(output),
                static_cast<int32_t>(total_floats));
          } catch (...) {
            std::free(output);
            callback(VE_ERR_NATIVE, 0, 0);
          }
        });
    if (enqueue_result != ve::EnqueueResult::accepted) {
      return enqueueError(enqueue_result);
    }
    return VE_OK;
  } catch (...) {
    return VE_ERR_NATIVE;
  }
}

}  // extern "C"
