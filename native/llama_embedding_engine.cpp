#include "llama_embedding_engine.h"

#include "llama.h"
#include "ve_api.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace ve {
namespace {

std::once_flag g_backend_init_once;

void silentLlamaLog(enum ggml_log_level, const char*, void*) {}

void initializeBackendOnce() {
  std::call_once(g_backend_init_once, []() {
#ifdef __APPLE__
    setenv("GGML_METAL_NO_RESIDENCY", "1", 0);
#endif
    llama_log_set(silentLlamaLog, nullptr);
    llama_backend_init();
  });
}

int resolveThreadCount(int requested) {
  if (requested > 0) {
    return requested;
  }
  const auto detected = static_cast<int>(std::thread::hardware_concurrency());
  return detected > 0 ? detected : 1;
}

void normalizeVector(float* vector, int dimension) {
  double sum = 0.0;
  for (int i = 0; i < dimension; ++i) {
    sum += static_cast<double>(vector[i]) *
           static_cast<double>(vector[i]);
  }

  const double norm = std::sqrt(sum);
  if (norm <= 1e-12) {
    return;
  }

  const double inverse = 1.0 / norm;
  for (int i = 0; i < dimension; ++i) {
    vector[i] =
        static_cast<float>(static_cast<double>(vector[i]) * inverse);
  }
}

void addBatchToken(
    llama_batch& batch,
    llama_token token,
    int32_t position,
    llama_seq_id sequence_id,
    bool logits) {
  batch.token[batch.n_tokens] = token;
  batch.pos[batch.n_tokens] = position;
  batch.n_seq_id[batch.n_tokens] = 1;
  batch.seq_id[batch.n_tokens][0] = sequence_id;
  batch.logits[batch.n_tokens] = logits ? 1 : 0;
  batch.n_tokens++;
}

}  // namespace

std::unique_ptr<LlamaEmbeddingEngine> LlamaEmbeddingEngine::create(
    const ModelConfig& config,
    int* error_code) {
  initializeBackendOnce();

  auto engine = std::unique_ptr<LlamaEmbeddingEngine>(
      new LlamaEmbeddingEngine());
  engine->context_size_ = config.n_ctx > 0 ? config.n_ctx : 2048;
  engine->thread_count_ = resolveThreadCount(config.n_threads);
  engine->pooling_type_ = config.pooling_type;
  engine->normalize_ = config.normalize;

  auto model_params = llama_model_default_params();
  model_params.n_gpu_layers = llama_supports_gpu_offload() ? -1 : 0;

  engine->model_ =
      llama_model_load_from_file(config.model_path.c_str(), model_params);
  if (engine->model_ == nullptr) {
    if (error_code != nullptr) *error_code = VE_ERR_LOAD_FAILED;
    return nullptr;
  }

  auto context_params = llama_context_default_params();
  context_params.n_ctx = static_cast<uint32_t>(engine->context_size_);
  context_params.n_batch = static_cast<uint32_t>(engine->context_size_);
  context_params.n_ubatch = static_cast<uint32_t>(engine->context_size_);
  context_params.n_threads = static_cast<int32_t>(engine->thread_count_);
  context_params.n_threads_batch = context_params.n_threads;
  context_params.pooling_type =
      static_cast<enum llama_pooling_type>(engine->pooling_type_);
  context_params.embeddings = true;

  engine->context_ = llama_init_from_model(engine->model_, context_params);
  if (engine->context_ == nullptr) {
    if (error_code != nullptr) *error_code = VE_ERR_LOAD_FAILED;
    return nullptr;
  }

  llama_set_embeddings(engine->context_, true);
  engine->vocab_ = llama_model_get_vocab(engine->model_);
  engine->model_embedding_dim_ = llama_model_n_embd_out(engine->model_);
  engine->output_dim_ = config.out_dim > 0
      ? std::min(config.out_dim, engine->model_embedding_dim_)
      : engine->model_embedding_dim_;

  if (error_code != nullptr) *error_code = VE_OK;
  return engine;
}

LlamaEmbeddingEngine::~LlamaEmbeddingEngine() {
  if (context_ != nullptr) {
    llama_free(context_);
  }
  if (model_ != nullptr) {
    llama_model_free(model_);
  }
}

int LlamaEmbeddingEngine::tokenize(
    const std::string& text,
    bool add_bos,
    std::vector<int32_t>* tokens) const {
  if (vocab_ == nullptr || tokens == nullptr) {
    return VE_ERR_NULL_ARG;
  }

  const auto text_length = static_cast<int32_t>(text.size());
  int capacity = std::max<int>(8, text_length + 8);

  auto tokenize = [&](bool bos) {
    tokens->assign(static_cast<size_t>(capacity), 0);
    int token_count = llama_tokenize(
        vocab_,
        text.data(),
        text_length,
        reinterpret_cast<llama_token*>(tokens->data()),
        capacity,
        bos,
        false);
    if (token_count < 0) {
      capacity = -token_count;
      tokens->assign(static_cast<size_t>(capacity), 0);
      token_count = llama_tokenize(
          vocab_,
          text.data(),
          text_length,
          reinterpret_cast<llama_token*>(tokens->data()),
          capacity,
          bos,
          false);
    }
    if (token_count > 0) {
      tokens->resize(static_cast<size_t>(token_count));
    }
    return token_count;
  };

  int token_count = tokenize(add_bos);
  if (token_count <= 0 && add_bos) {
    token_count = tokenize(false);
  }
  return token_count;
}

int LlamaEmbeddingEngine::runEmbedding(
    const std::vector<int32_t>& tokens) {
  llama_batch batch =
      llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);

  for (int32_t i = 0; i < static_cast<int32_t>(tokens.size()); ++i) {
    addBatchToken(
        batch,
        static_cast<llama_token>(tokens[static_cast<size_t>(i)]),
        i,
        0,
        true);
  }

  int result = 0;
  if (llama_model_has_decoder(model_)) {
    llama_memory_clear(llama_get_memory(context_), true);
    result = llama_decode(context_, batch);
  } else {
    result = llama_encode(context_, batch);
  }

  llama_batch_free(batch);
  return result;
}

int LlamaEmbeddingEngine::copyEmbedding(float* output) const {
  float* embedding = llama_get_embeddings_seq(context_, 0);
  if (embedding == nullptr) {
    embedding = llama_get_embeddings_ith(context_, -1);
  }
  if (embedding == nullptr) {
    return VE_ERR_NO_EMBED;
  }

  const int copy_dimension = std::min(output_dim_, model_embedding_dim_);
  std::memcpy(
      output,
      embedding,
      static_cast<size_t>(copy_dimension) * sizeof(float));

  if (copy_dimension < output_dim_) {
    std::memset(
        output + copy_dimension,
        0,
        static_cast<size_t>(output_dim_ - copy_dimension) * sizeof(float));
  }

  if (normalize_) {
    normalizeVector(output, output_dim_);
  }
  return VE_OK;
}

int LlamaEmbeddingEngine::embed(const std::string& text, float* output) {
  if (output == nullptr) {
    return VE_ERR_NULL_ARG;
  }

  std::vector<int32_t> tokens;
  const int token_count = tokenize(text, true, &tokens);
  if (token_count <= 0) {
    return VE_ERR_TOKENIZE;
  }
  if (token_count > context_size_) {
    return VE_ERR_INVALID_ARG;
  }
  if (runEmbedding(tokens) != 0) {
    return VE_ERR_DECODE;
  }
  return copyEmbedding(output);
}

int LlamaEmbeddingEngine::embedBatch(
    const std::vector<std::string>& texts,
    float* output) {
  if (output == nullptr) {
    return VE_ERR_NULL_ARG;
  }
  if (texts.empty()) {
    return VE_ERR_INVALID_ARG;
  }

  for (size_t i = 0; i < texts.size(); ++i) {
    const int status = embed(
        texts[i], output + i * static_cast<size_t>(output_dim_));
    if (status != VE_OK) {
      return status;
    }
  }
  return VE_OK;
}

}  // namespace ve
