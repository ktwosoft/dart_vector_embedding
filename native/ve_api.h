#ifndef DART_VECTOR_EMBEDDING_VE_API_H_
#define DART_VECTOR_EMBEDDING_VE_API_H_

#include <stdint.h>

#ifdef _WIN32
#define VE_EXPORT __declspec(dllexport)
#else
#define VE_EXPORT
#endif

enum VeErrorCode {
  VE_OK = 0,
  VE_ERR_NULL_ARG = -1,
  VE_ERR_INVALID_ARG = -2,
  VE_ERR_CONFIG_MISMATCH = -3,
  VE_ERR_QUEUE_FULL = -4,
  VE_ERR_LOAD_FAILED = -5,
  VE_ERR_TOKENIZE = -6,
  VE_ERR_DECODE = -7,
  VE_ERR_NO_EMBED = -8,
  VE_ERR_NATIVE = -10,
};

typedef void (*VeAsyncOpenCallback)(
    int32_t,
    intptr_t,
    int32_t);
typedef void (*VeAsyncStatusCallback)(int32_t);
typedef void (*VeAsyncEmbeddingCallback)(int32_t, intptr_t, int32_t);

#ifdef __cplusplus
extern "C" {
#endif

VE_EXPORT int ve_abi_version(void);
VE_EXPORT void ve_free(void* ptr);

VE_EXPORT void* ve_open(
    const char* model_path,
    int out_dim,
    int n_ctx,
    int n_threads,
    int pooling_type,
    int normalize,
    int* error_code);
VE_EXPORT int ve_open_async(
    const char* model_path,
    int out_dim,
    int n_ctx,
    int n_threads,
    int pooling_type,
    int normalize,
    VeAsyncOpenCallback callback);

VE_EXPORT int ve_close(void* handle);
VE_EXPORT int ve_close_async(void* handle, VeAsyncStatusCallback callback);

VE_EXPORT int ve_embed_async(
    void* handle,
    const char* text,
    VeAsyncEmbeddingCallback callback);

VE_EXPORT int ve_embed_batch_async(
    void* handle,
    const char** texts,
    int n,
    VeAsyncEmbeddingCallback callback);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // DART_VECTOR_EMBEDDING_VE_API_H_
