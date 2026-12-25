# Tuning log

Record every kernel or dispatch change that claims a performance win on
hardware. Keep shader math and tile constants (`KPAD`, workgroup sizes, and
related literals) frozen until a Strix Halo (`gfx1151`) box is available for
ABBA measurement.

Do not merge a tuning PR that lacks a completed run entry or that omits a
rejected alternative when one was tried.

## ABBA run template

Copy this block for each candidate.

```
### YYYY-MM-DD — short title

- Hardware: (example: Strix Halo gfx1151, RADV, Mesa version)
- Binary: git SHA
- Model / quant:
- Prompt or bench shape: pp=  tg=
- Env: REDPYRE_NO_COOPMAT=  other flags=

ABBA order (A = baseline, B = candidate):

| Slot | Variant | pp tok/s | tg tok/s | notes |
| --- | --- | --- | --- | --- |
| 1 | A |  |  |  |
| 2 | B |  |  |  |
| 3 | B |  |  |  |
| 4 | A |  |  |  |

Greedy token digest (first N generated ids, or SHA-256 of the id list):

- Baseline:
- Candidate:
- Match: yes / no

Verify (`redpyre verify --backend vk`):

- max abs diff:
- cosine:
- KL:
- greedy match:

Decision: accept / reject
Reason:
```

## Greedy token digest

1. Run the same prompt with `--dump-tokens` on baseline and candidate.
2. Confirm the generated id list is identical for greedy decode.
3. If ids diverge, reject the candidate even if tok/s improved.
4. Paste the id prefix or a digest of the full list into the ABBA block.

## Rejected optimizations

| Date | Candidate | Why it was rejected | Evidence |
| --- | --- | --- | --- |
| 2026-12-25 | `gemm_mxfp4_grouped_coop` & `gemm_q8_grouped_coop` `KPAD=36` + 2-threads/row dequant (Exp C) | Regressed `pp2048` by -2.5% in ABBA despite lower VGPRs (96->72) and LDS (14336->13312 B), due to redundant `e8m0` scale loads and altered LDS stride banking | ABBA `pp2048`: A mean 501.78 tok/s (503.38, 500.18) vs B mean 489.31 tok/s (487.01, 491.61); `pp512` flat (474.93 vs 475.10). Reverted. |

## Accepted changes

| Date | Change | Hardware | ABBA result | Digest match |
| --- | --- | --- | --- | --- |
| 2026-12-25 | Dense coopmat GEMM (`gemm_q8_0_coop`, `gemm_mxfp4_coop`) `KPAD=36` + 2-slot `tile_c` epilogue + `load_u32` (23552->16384 B LDS, 4->8 waves/SIMD) | Strix Halo `gfx1151`, RADV Mesa 26.3.1 | `pp512` +17.1% (405.82->475.36 tok/s), `pp2048` +16.9% (427.92->500.11 tok/s) | yes (100% exact) |
| 2026-12-25 | Grouped batch verify (`gemm_mxfp4_grouped_batch`, `gemm_q8_grouped_batch`) 8-tok Y-tiling + contiguous expert runs + Wave32 zero-barrier fast path | Strix Halo `gfx1151`, RADV Mesa 26.3.1 | `pp512 tg128` MTP d3 +5.5% (21.22->22.39 tok/s), 4-row verify 62.82->59.90 ms (-4.6%), VGPR 144->96, Waves 10->16 | yes (100% exact) |

### 2026-12-25 — PR #9 gfx1151 Phase 1: dense coopmat 8-wave occupancy + Wave32 tiled grouped verify

- Hardware: AMD Strix Halo Ryzen AI MAX+ 395, Radeon 8060S (`gfx1151`, 40 CUs, 4 GiB VRAM + 96 GiB GTT, 121 GiB RAM), RADV Mesa `1:26.3.1-3`, Linux `7.3.10-6-omarchy`
- Baseline binary: `c7413f69` (`main`)
- Candidate commits: `974d8f4` (Exp A) + `f7ef3ba` (Exp B) on branch `pr9-gfx1151-tuning`
- Model / quant: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`
- Env: default (`REDPYRE_NO_COOPMAT` unset, Wave32 + FP16 16x16x16 coopmat active)

#### Combined ABBA (`A = main c7413f69`, `B = Exp A + Exp B`)

| Slot | Variant | pp512 (tok/s) | tg128 plain (tok/s) | pp2048 (tok/s) | tg64 plain (tok/s) | pp512 MTP d3 (tok/s) | tg128 MTP d3 (tok/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | 409.30 | 29.66 | 428.60 | 27.56 | 394.20 | 21.12 |
| 2 | B | 477.50 | 29.88 | 498.46 | 27.49 | 461.38 | 22.34 |
| 3 | B | 475.89 | 29.92 | 499.63 | 27.58 | 453.92 | 21.74 |
| 4 | A | 388.48 | 29.74 | 413.39 | 27.41 | 392.42 | 21.36 |
| **Mean** | **A -> B** | **398.89 -> 476.70 (+19.5%)** | **29.70 -> 29.90 (+0.7%)** | **421.00 -> 499.05 (+18.5%)** | **27.49 -> 27.54 (+0.2%)** | **393.31 -> 457.65 (+16.4%)** | **21.24 -> 22.04 (+3.8%)** |

#### RADV `shaderstats` before / after (`MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats`)

| Shader | VGPR (before -> after) | LDS B (before -> after) | Waves/SIMD (before -> after) |
| --- | --- | --- | --- |
| `gemm_q8_coop` | 120 -> 120 | 23552 -> 16384 | 4 -> 8 |
| `gemm_mxfp4_coop` | 120 -> 120 | 23552 -> 16384 | 4 -> 8 |
| `gemm_mxfp4_g_batch` | 144 -> 96 (Wave32) | 1024 -> 1024 | 10 -> 16 |
| `gemm_q8_g_batch` | 144 -> 96 (Wave32) | 1024 -> 1024 | 10 -> 16 |

#### 1–16 row verify-cost curve (`forward_tokens_trace` + checkpoint/commit, median of 5 runs)

| Rows | Baseline `c7413f69` total (ms) | Exp A+B total (ms) | Delta | Exp A+B ms/row |
| --- | --- | --- | --- | --- |
| 1 | 36.18 | 35.62 | -1.5% | 35.62 |
| 2 | 51.83 | 49.98 | -3.6% | 24.99 |
| 3 | 57.51 | 55.87 | -2.9% | 18.62 |
| 4 | 62.82 | 59.90 | -4.6% | 14.98 |
| 5 | 68.84 | 67.07 | -2.6% | 13.41 |
| 6 | 76.13 | 72.06 | -5.3% | 12.01 |
| 7 | 79.49 | 78.82 | -0.8% | 11.26 |
| 8 | 84.61 | 85.64 | +1.2% | 10.71 |
| 9 | 90.03 | 89.59 | -0.5% | 9.95 |
| 10 | 96.77 | 96.97 | +0.2% | 9.70 |
| 12 | 104.86 | 105.90 | +1.0% | 8.82 |
| 16 | 125.66 | 126.47 | +0.6% | 7.90 |

#### Greedy token parity & stability

- Raw prompt 64-token greedy IDs (plain & MTP d3): 100% identical across baseline `c7413f69`, Exp A, and Exp A+B (`[80727, 1327, 24374, 2715, 1413, ..., 57031, 42418, 1046]`).
- Chat prompt 96-token greedy IDs (`--chat --reasoning-effort low`, MTP d2/d3/d4/d5): 100% identical across baseline `A d3` and candidate `B d2/d3/d4/d5` (`[34, 1073, 9420, 14852, 1376, ..., 150252, 81505, 14227]`).
- `spirv-val --target-env vulkan1.2`: 85/85 SPIR-V files valid.
- `amdgpu` kernel messages across all runs: `0`.

Decision: accept Exp A + Exp B; reject Exp C (see tables above).
