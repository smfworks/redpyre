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
|  |  |  |  |

## Accepted changes

| Date | Change | Hardware | ABBA result | Digest match |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |
