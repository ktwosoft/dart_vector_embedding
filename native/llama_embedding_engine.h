#ifndef DART_VECTOR_EMBEDDING_LLAMA_EMBEDDING_ENGINE_H_
#define DART_VECTOR_EMBEDDING_LLAMA_EMBEDDING_ENGINE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_context;
struct llama_model;
struct llama_vocab;

namespace ve {

struct ModelConfig {
  std::string model_path;
  int out_dim = 0;
  int n_ctx = 2048;
  int n_threads = 0;
  int pooling_type = 0;
  bool normalize = true;
};

class LlamaEmbeddingEngine {
 public:
  static std::unique_ptr<LlamaEmbeddingEngine> create(
      const ModelConfig& config,
      int* error_code);

  ~LlamaEmbeddingEngine();

  LlamaEmbeddingEngine(const LlamaEmbeddingEngine&) = delete;
  LlamaEmbeddingEngine& operator=(const LlamaEmbeddingEngine&) = delete;

  int embed(const std::string& text, float* output);
  int embedBatch(const std::vector<std::string>& texts, float* output);

  int modelEmbeddingDim() const { return model_embedding_dim_; }
  int outputDim() const { return output_dim_; }
  int contextSize() const { return context_size_; }
  int threadCount() const { return thread_count_; }
  int poolingType() const { return pooling_type_; }
  bool normalize() const { return normalize_; }

 private:
  LlamaEmbeddingEngine() = default;

  int tokenize(
      const std::string& text,
      bool add_bos,
      std::vector<int32_t>* tokens) const;
  int runEmbedding(const std::vector<int32_t>& tokens);
  int copyEmbedding(float* output) const;

  llama_model* model_ = nullptr;
  llama_context* context_ = nullptr;
  const llama_vocab* vocab_ = nullptr;

  int model_embedding_dim_ = 0;
  int output_dim_ = 0;
  int context_size_ = 2048;
  int thread_count_ = 0;
  int pooling_type_ = 0;
  bool normalize_ = true;
};

}  // namespace ve

#endif  // DART_VECTOR_EMBEDDING_LLAMA_EMBEDDING_ENGINE_H_
