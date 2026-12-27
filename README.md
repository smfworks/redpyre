<p align="center">
  <img src="docs/assets/redpyre-hero.jpg" alt="RedPyre" width="100%" />
</p>

# RedPyre

> [!WARNING]
> **Early Development.** RedPyre is in **early development**. Phase 1 is an active build: APIs, shaders, and the CLI are evolving rapidly, and the engine is not yet production-ready.

MIT-licensed Rust + Vulkan (`ash` / SPIR-V) LLM inference engine engineered for **AMD Strix Halo** (`gfx1151` / RDNA 3.5, Radeon 8060S, 40 CUs, unified LPDDR5X-8000).

Phase 1 is a verified single-stream Dense + MoE engine: Vulkan/RADV primary backend, CPU reference backend for headless CI, zero-copy GGUF v3 and Safetensors loaders, Wave32 fused-dequant matvec shaders, GQA attention, and a `redpyre` CLI.

## Architecture

```
redpyre-cli          probe / run / bench / serve / verify
    │
redpyre-core         Dense Llama/Qwen + MoE runtime, KV cache, sampling, tokenizer
    │
redpyre-hal          ~18-op ComputeBackend trait
    ├── CPU reference (always available)
    └── redpyre-vk   Vulkan / Mesa RADV (`ash`)
redpyre-formats      GGUF v3 + Safetensors mmap loaders, Q8_0 / Q4_K / Q5_K / Q6_K dequant
```

The HAL stays narrow so Phase 4 can add an optional HIP/`rocWMMA` backend without rewriting the scheduler, KV cache, or model graphs.

Target decode is memory-bandwidth bound. The Phase 1 roofline uses the measured **210 GB/s** GPU ceiling on Strix Halo. Prefill WMMA, paged KV, FITQ, and speculative decoding land in later phases.

## Target hardware

- APU: AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, Wave32, 32 MiB Infinity Cache)
- Memory: unified LPDDR5X-8000; keep the BIOS UMA carve-out small and size GTT for GPU-allocatable RAM
- Host: Omarchy Linux; Mesa RADV; `glslc` or `glslangValidator` optional at build time (precompiled SPIR-V is vendored)
- Also builds on macOS (MoltenVK) and Windows (`vulkan-1.dll`); those hosts are CI-built and awaiting hardware benchmarks. See [docs/PLATFORMS.md](docs/PLATFORMS.md).

## Build

```bash
cargo build --release
```

`cargo build` and `cargo test` succeed without a Vulkan GPU. If `glslc` or `glslangValidator` is present, shaders are rebuilt; otherwise the checked-in SPIR-V blobs are used.

Linux, macOS, and Windows build notes, Vulkan loader names, and UMA/GTT differences are in [docs/PLATFORMS.md](docs/PLATFORMS.md). Hardware tuning records belong in [docs/TUNING-LOG.md](docs/TUNING-LOG.md).

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
```

## CLI

```bash
# Capabilities: Vulkan devices, heaps, Wave32 subgroup, cooperative matrix, UMA/GTT
./target/release/redpyre probe

# Generation (CPU reference or Vulkan)
./target/release/redpyre run --model model.gguf --prompt "Hello" --max-tokens 64 --backend vk

# Roofline: pp/tg tok/s, effective GB/s, % of 210 GB/s
./target/release/redpyre bench --model model.gguf --pp 512 --tg 128 --backend vk

# Correctness vs CPU reference: max abs diff, cosine, KL, greedy token match
./target/release/redpyre verify --model model.gguf --backend vk
```

Supported weights: GGUF `F32` / `F16` / `BF16` / `Q8_0` / `Q4_K` / `Q5_K` / `Q6_K` / `MXFP4`, Safetensors `F32` / `F16` / `BF16` (including sharded `model.safetensors.index.json` directories). Qwen3 / Qwen3-MoE per-head Q/K RMSNorm is applied before RoPE.

NemoChonk Nano (`general.architecture = nemochonk`) loads from the ggml-org MXFP4 GGUF, including Tekken `tekken-num3` tokenization (BOS 1, EOS 2).

```bash
# Real checkpoint on Strix Halo
./target/release/redpyre tokenize \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --prompt "What is the capital of France?" --chat --reasoning-effort high

./target/release/redpyre run \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --prompt "What is the capital of France?" --max-tokens 64 --backend vk --chat --reasoning-effort high --dump-tokens

./target/release/redpyre bench \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --pp 512 --tg 128 --backend vk

# OpenAI-compatible HTTP server (optional MTP draft)
./target/release/redpyre serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --mtp-model /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --host 127.0.0.1 --port 8080 --backend vk
```

### Chat, reasoning and tools

The OpenAI-compatible `/v1/chat/completions` endpoint supports Hermes Agent with NemoChonk's native Tekken / Mistral v15 format.

- Supply OpenAI function definitions in `tools`. Each function needs a unique name of 1–64 ASCII letters, digits, underscores or hyphens. The prompt places `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` before `[MODEL_SETTINGS]` and preserves JSON key order and Hugging Face / llama.cpp spacing.
- Set `tool_choice` to `auto`, `none`, `required` or a named function such as `{"type":"function","function":{"name":"lookup"}}`. Required and named choices need a positive token budget and a model that supports tools. Invalid requests return HTTP 400 before streaming begins.
- A response may start with whitespace and `[THINK]...[/THINK]` blocks. Their text goes to `reasoning_content`. The server recognizes native control tokens by tokenizer metadata. Ordinary tokens spelling markers remain literal text.
- The server accepts `[TOOL_CALLS]name[ARGS]{...}` for offered functions, including after an assistant preamble. Both JSON and SSE preserve the preamble in `content` alongside `tool_calls`. The server waits for a complete JSON object and the next control or end of generation before sending a call. Parallel calls have distinct IDs. With `parallel_tool_calls: false` the server returns only the first eligible call.
- Normal tool completion sets `finish_reason` to `tool_calls`. Malformed or incomplete calls stay in `content`. A token limit interrupting a call keeps `length`, including for required and named choices. If the model otherwise fails to make a required or named call, the server returns HTTP 500 with `server_error` or an SSE error event.
- In multi-turn history, identify each assistant call with an `id` and each following tool result with the matching `tool_call_id`. Results are rendered once each in call order as `[TOOL_RESULTS]...[/TOOL_RESULTS]`. Consecutive assistant messages share one `</s>`.
- NemoChonk accepts `reasoning_effort` at the top level or in `chat_template_kwargs`. The nested value takes precedence. `none`, `minimal` and `low` map to `low`. `medium` and `high` map to `high` (the default). `xhigh`, `max` and `ultra` map to `max`. Plain chat models ignore effort settings.

The Rust helper `parse_chat_output(text, true)` has no token IDs. It treats a complete call at the end of a preamble as intentional. A literal example with identical text can therefore parse as a call. Use `false` to disable call extraction when reading plain text.

### Verify a checkpoint

```bash
./target/release/redpyre verify \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --prompt "Hello" --backend vk
```

Compare `--dump-tokens` output with the llama.cpp b13517 non-MTP greedy references. The factual chat prompt must start with input ids `[1, 36, 3745, 69242, ...]` and the first generated token is `[THINK]` (id 34). llama.cpp Vulkan on that machine measured about 569 tok/s prefill at 512 tokens and 32.3 tok/s decode.

Vulkan decode records successive dispatches into one command buffer and submits when the host reads a buffer or a recorded buffer is dropped. Attention uses online softmax and is not capped at 2048 tokens.

Prefill uses `VK_KHR_cooperative_matrix` 16×16×16 FP16 MMA when the device reports that shape. Set `REDPYRE_NO_COOPMAT=1` to force the tiled fallback kernels. MTP prompt priming runs as one batched NextN pass over the prompt hidden states.

Mapped GGUF/Safetensors files must not be truncated or rewritten while loaded.

## Credits

See [CREDITS.md](CREDITS.md) for GGUF/GGML format and quantization attribution,
Safetensors, and dependency licenses.

## License

MIT — Copyright 2026 SMF Works / Michael Gannotti. See [LICENSE](LICENSE).

