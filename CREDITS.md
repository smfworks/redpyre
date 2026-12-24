# Credits

RedPyre is MIT-licensed. The engine reimplements public model-file formats and
quantization layouts; it does not vendor those projects' source.

## Formats and layouts

- **GGUF / GGML** file format, tensor type codes, and the `Q8_0` / `Q4_K` / `Q5_K` / `Q6_K` / `MXFP4`
  block layouts follow the public specifications from
  [ggml](https://github.com/ggml-org/ggml) and
  [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
- **NemoChonk** (`nemochonk`) graph, tensor names, Tekken `tekken-num3`
  pretokenization, Gated DeltaProduct, lightning indexer, latent MoE, and
  hyper-connection semantics follow the public llama.cpp implementation
  (PRs [#35028](https://github.com/ggml-org/llama.cpp/pull/35028) and
  [#35052](https://github.com/ggml-org/llama.cpp/pull/35052), MIT).
- Architecture notes for Gated DeltaProduct and wide residuals were checked
  against Mia AI Lab's Apache-2.0 CUDA engine
  [NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark](https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark).
  No CUDA kernels were copied.
- Interleaved RoPE pairing follows the llama.cpp "NORM" convention used by Llama
  GGUF models. NeoX half-head RoPE follows the Qwen2 / GPT-NeoX convention.
- **Safetensors** layout follows the public Hugging Face Safetensors format.
- Speculative decoding verification follows Leviathan, Kalman, Matias,
  "Fast Inference from Transformers via Speculative Decoding" (2023).

## Rust crates

| Crate | License |
| --- | --- |
| ash | MIT OR Apache-2.0 |
| memmap2 | MIT OR Apache-2.0 |
| half | MIT OR Apache-2.0 |
| bytemuck | Zlib OR Apache-2.0 OR MIT |
| serde / serde_json | MIT OR Apache-2.0 |
| byteorder | Unlicense OR MIT |
| clap | MIT OR Apache-2.0 |
| thiserror | MIT OR Apache-2.0 |
| anyhow | MIT OR Apache-2.0 |
| rand / rand_chacha | MIT OR Apache-2.0 |
| axum / tokio / tower / tokio-stream | MIT |

See `Cargo.lock` for exact versions.
