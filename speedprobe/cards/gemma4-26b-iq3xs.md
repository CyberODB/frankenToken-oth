# Model card: gemma4-26b_iq3xs.gguf

Fitted 2026-11-14 14:04 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, engine default context (no --ctx).

## Recommended launch

```
ft serve --model-path "E:/ai-hot/gemma4-26b_iq3xs.gguf" --moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536
```

- Decode: **89.79 tok/s** as stamped (this exact line in one run); ladder run of the same config 87.9 tok/s (plain decode); plain best 96.7 tok/s
- As-stamped run (decode + 5k prompt): decode 89.79 tok/s, p5k 81.3 tok/s; minRAM 4.32 GiB, maxVRAM 13.56 GiB
- Context floor 65536 tokens: **NOT met** (55296 tokens fit)

## What failed / try next / turned off

- **Failed: context floor.** 55296 of 65536 tokens fit. Try: 8-bit KV gave no real gain here, fewer expert slots, `--max-running-requests 1`, or a lower floor (`--ctx-floor`, now 65536).

## Model

- gemma4, 30 layers, 128 experts (8 used), file 11.57 GiB (experts 9.98, dense 1.58)
- Expert tensors: {'Q5_0': 14, 'IQ3_S': 7, 'IQ3_XXS': 23, 'IQ4_NL': 16}
- KV ~420 KiB/token (bf16 estimate): 32k context ~13.125 GiB
- Vision: none
- MTP: none on disk
- Size-check verdict: hybrid (host need 14.98 GiB text, 14.98 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.80` (decode) | decode 96.7 tok/s; minRAM 3.72 GiB, maxVRAM 14.46 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.85` (decode) | decode 96.83 tok/s; minRAM 3.96 GiB, maxVRAM 15.22 GiB |
| 6-slots | `--moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536` (decode,p5k) | decode 87.9 tok/s, p5k 81.68 tok/s; minRAM 4.3 GiB, maxVRAM 13.56 GiB |
| 7-final | `--moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536` (decode,p5k) | decode 89.79 tok/s, p5k 81.3 tok/s; minRAM 4.32 GiB, maxVRAM 13.56 GiB |
| 8-ctx | `--moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536` (decode,p64k) | FAIL: [WinError 10054] An existing connection was forcibly closed by the remote host; minRAM 4.39 GiB, maxVRAM 13.61 GiB |
| 8-ctx | `--moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536` (decode,p53k) | decode 87.03 tok/s, p53k 60.82 tok/s; minRAM 4.32 GiB, maxVRAM 13.89 GiB |
| 8-kv8 | `--moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536 --kv-cache-dtype fp8_per_token_head` (decode) | decode 85.29 tok/s; minRAM 4.45 GiB, maxVRAM 13.98 GiB |

## Context

- Confirmed context on top of the winner: **55296 tokens** (engine KV 65546 tokens; model max 262144); fill test 53K prompt, 60.82 tok/s decode at that depth

## 8-bit KV (lossy, not in the launch line)

- `--kv-cache-dtype fp8_per_token_head` on the as-stamped config: KV **65618 tokens** (16-bit: 65546), decode 85.29 tok/s (16-bit: 89.79); decode-test text worded differently (an exact-text check: different wording is expected and says nothing about accuracy).
- Measured cost (ctx_rot, 35B distill, 2026-11-14): 8K 7/10 vs 9/10 at 16-bit (paraphrase decoys and a count), and one hang in a 30K prefill. Use it when the 16-bit context is too short, not by default.

## Expert slots against context

--slots-mode auto: the engine sized the slots itself (--moe-cache-auto, KV floor 65536 tokens): **1864 slots**. Loaded at context 262144.

| slots | decode tok/s | 5K prefill tok/s | KV tokens | max VRAM GiB |
|---|---|---|---|---|
| 1864 | 87.9 | 2608.4 | 65546 | 13.56 |

## Notes

- no MTP draft head on disk; spec decoding skipped
- no tune result for class gemma4-moe: no tune flags applied. Run once with --tune (BENCH_FT_FIT_TUNE=1).
- 64K prompt on a 65546-token context failed: [WinError 10054] An existing connection was forcibly closed by the remote host
- context 55296 is under the floor of 65536 tokens: this config does not meet the goal
- 8-bit KV rescue: no real gain (65618 KV tokens vs 65546 at 16-bit); not offered
