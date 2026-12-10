# Model card: LiquidAI_LFM2-24B-A2B-Q5_K_L.gguf

Fitted 2026-11-14 14:12 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, engine default context (no --ctx).

## Recommended launch

```
ft serve --model-path "E:/ai-hot/LiquidAI_LFM2-24B-A2B-Q5_K_L.gguf" --moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536
```

- Decode: **99.45 tok/s** as stamped (this exact line in one run); ladder run of the same config 97.99 tok/s (plain decode); plain best 110.2 tok/s
- As-stamped run (decode + 5k prompt): decode 99.45 tok/s, p5k 101.62 tok/s; minRAM 1.94 GiB, maxVRAM 15.55 GiB
- Context floor 65536 tokens: **met** (65536 tokens fit)

## Model

- lfm2moe, 40 layers, 64 experts (4 used), file 15.8 GiB (experts 15.14, dense 0.65)
- Expert tensors: {'Q6_K': 18, 'Q5_K': 96}
- KV ~20 KiB/token (bf16 estimate): 32k context ~0.625 GiB
- Vision: none
- MTP: none on disk
- Size-check verdict: tight (host need 20.14 GiB text, 20.14 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.80` (decode) | decode 110.2 tok/s; minRAM 3.1 GiB, maxVRAM 14.72 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.85` (decode) | decode 97.96 tok/s; minRAM 1.82 GiB, maxVRAM 15.69 GiB |
| 6-slots | `--moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536` (decode,p5k) | decode 97.99 tok/s, p5k 122.55 tok/s; minRAM 2.44 GiB, maxVRAM 15.47 GiB |
| 7-final | `--moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536` (decode,p5k) | decode 99.45 tok/s, p5k 101.62 tok/s; minRAM 1.94 GiB, maxVRAM 15.55 GiB |
| 8-ctx | `--moe-strategy hybrid --memory-ratio 0.80 --moe-cache-auto --kv-reserve-tokens 65536` (decode,p64k) | decode 103.49 tok/s, p64k 95.69 tok/s; minRAM 2.08 GiB, maxVRAM 15.66 GiB |

## Context

- Confirmed context on top of the winner: **65536 tokens** (engine KV 65714 tokens; model max 128000); fill test 64K prompt, 95.69 tok/s decode at that depth

## Expert slots against context

--slots-mode auto: the engine sized the slots itself (--moe-cache-auto, KV floor 65536 tokens): **1711 slots**. Loaded at context 128000.

| slots | decode tok/s | 5K prefill tok/s | KV tokens | max VRAM GiB |
|---|---|---|---|---|
| 1711 | 97.99 | 3217.1 | 65714 | 15.47 |

## Notes

- no MTP draft head on disk; spec decoding skipped
- no tune result for class lfm2moe-moe: no tune flags applied. Run once with --tune (BENCH_FT_FIT_TUNE=1).
- 8-bit KV not run: the 16-bit KV holds the context floor
