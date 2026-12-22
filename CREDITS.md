# Credits

RedPyre is MIT-licensed. The engine reimplements public model-file formats and
quantization layouts; it does not vendor those projects' source.

## Formats and layouts

- **GGUF / GGML** file format, tensor type codes, and the `Q8_0` / `Q4_K` block
  layouts follow the public specifications from
  [ggml](https://github.com/ggml-org/ggml) and
  [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
- Interleaved RoPE pairing follows the llama.cpp "NORM" convention used by Llama
  GGUF models. NeoX half-head RoPE follows the Qwen2 / GPT-NeoX convention.
- **Safetensors** layout follows the public Hugging Face Safetensors format.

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

See `Cargo.lock` for exact versions.
