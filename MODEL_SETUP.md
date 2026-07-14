# Model Setup — EmbeddingGemma 300M

Get a GGUF model for use with `dart_vector_embedding`.

---

## Download pre-converted GGUF (recommended)

Google provides a QAT-quantized Q4_0 GGUF. No conversion needed, no gated
access required.

```sh
mkdir -p models
curl -L \
  https://huggingface.co/ggml-org/embeddinggemma-300M-qat-q4_0-GGUF/resolve/main/embeddinggemma-300M-qat-Q4_0.gguf \
  -o models/embeddinggemma-300M-qat-Q4_0.gguf
```

Downloads to `models/embeddinggemma-300M-qat-Q4_0.gguf`.

The model is approximately 278 MB. It comes from the
[ggml-org EmbeddingGemma GGUF repository](https://huggingface.co/ggml-org/embeddinggemma-300M-qat-q4_0-GGUF).
