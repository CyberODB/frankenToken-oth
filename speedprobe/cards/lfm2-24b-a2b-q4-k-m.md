# Model card: LFM2-24B-A2B-Q4_K_M.gguf

Fitted 2026-11-23 02:47 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, every run at context 65536 (--max-seq-len-override).

## Recommended launch

```
ft serve --model-path "E:/ai-models/ft-models/LiquidAI_LFM2-24B-A2B-GGUF/LFM2-24B-A2B-Q4_K_M.gguf" --moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-auto --kv-reserve-tokens 65536 --moe-hybrid-max-fetch 2 --moe-locked-max-fetch 4
```

Fitted with FREETOKEN_DESKTOP_RESERVE_GB=1 on every run (VRAM held back for the desktop); serve with the same value.

- Decode: **140.33 tok/s** as stamped (this exact line in one run); ladder run of the same config 138.59 tok/s (plain decode); plain best 139.16 tok/s
- As-stamped run (decode + 5k prompt): decode_warm 106.04 tok/s, decode 140.33 tok/s, p5k 129.79 tok/s; minRAM 5.59 GiB, maxVRAM 15.64 GiB
- Context goal 65536 tokens, floor 32768: **under goal** (over the floor: usable) (36864 tokens fit)

## What failed / try next / turned off

- **Under goal: context.** 36864 tokens fit: over the floor of 32768, under the goal of 65536. The launch line is usable. For more context: 8-bit KV (lossy; rerun with `FT_FIT_KV8=1`), fewer expert slots, `--max-running-requests 1`, a smaller quant.

## Model

- lfm2moe, 40 layers, 64 experts (4 used), file 13.42 GiB (experts 12.89, dense 0.53)
- Expert tensors: {'Q6_K': 18, 'Q4_K': 96}
- KV ~20 KiB/token (bf16 estimate): 32k context ~0.625 GiB
- Vision: none
- MTP: none on disk
- Size-check verdict: hybrid (host need 17.89 GiB text, 17.89 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 95.45 tok/s, decode 111.29 tok/s; minRAM 4.79 GiB, maxVRAM 14.02 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.85 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 103.15 tok/s, decode 128.85 tok/s; minRAM 4.73 GiB, maxVRAM 14.77 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode) | decode_warm 106.02 tok/s, decode 139.16 tok/s; minRAM 4.83 GiB, maxVRAM 15.51 GiB |
| 6-slots | `--moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-auto --kv-reserve-tokens 65536` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 106.1 tok/s, decode 138.59 tok/s, p5k 130.24 tok/s; minRAM 4.37 GiB, maxVRAM 15.65 GiB |
| 7-final | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-auto --kv-reserve-tokens 65536 --moe-hybrid-max-fetch 2 --moe-locked-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p5k) | decode_warm 106.04 tok/s, decode 140.33 tok/s, p5k 129.79 tok/s; minRAM 5.59 GiB, maxVRAM 15.64 GiB |
| 8-ctx | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-auto --kv-reserve-tokens 65536 --moe-hybrid-max-fetch 2 --moe-locked-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p64k,n64k) | decode_warm 106.18 tok/s, decode 140.81 tok/s, p64k 105.28 tok/s, n64k 109.85 tok/s; minRAM 4.91 GiB, maxVRAM 15.64 GiB |
| 8-ctx | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-auto --kv-reserve-tokens 65536 --moe-hybrid-max-fetch 2 --moe-locked-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p47k,n47k) | decode_warm 106.98 tok/s, decode 140.88 tok/s, p47k 116.05 tok/s, n47k 106.24 tok/s; minRAM 5.14 GiB, maxVRAM 15.64 GiB |
| 8-ctx | `--moe-strategy hybrid --memory-ratio 0.90 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --moe-cache-auto --kv-reserve-tokens 65536 --moe-hybrid-max-fetch 2 --moe-locked-max-fetch 4` {'FREETOKEN_DESKTOP_RESERVE_GB': '1'} (decode,p35k,n35k) | decode_warm 110.02 tok/s, decode 141.05 tok/s, p35k 119.04 tok/s, n35k 102.33 tok/s; minRAM 3.36 GiB, maxVRAM 15.64 GiB |

## Context

- Confirmed context on top of the winner: **36864 tokens** (engine KV 65755 tokens; model max 128000); fill test 35K prompt, 119.04 tok/s decode at that depth

## Expert slots against context

--slots-mode auto: the engine sized the slots itself (--moe-cache-auto, KV floor 65536 tokens): **2163 slots**. Loaded at context 128000.

| slots | decode tok/s | 5K prefill tok/s | KV tokens | max VRAM GiB |
|---|---|---|---|---|
| 2163 | 138.59 | 2247.9 | 65755 | 15.65 |

Flags below come from the tune run of 2026-11-23 02:39 on LFM2-24B-A2B-Q4_K_M.gguf (class lfm2moe-moe); this fit only ran them in the as-stamped run.

## Flags

- `hybrid-max-fetch` (safe, lossless True): `--moe-hybrid-max-fetch 0`: decode_warm 85.73 tok/s, decode 101.81 tok/s, p5k 98.53 tok/s; minRAM 4.43 GiB, maxVRAM 15.65 GiB; decode+total:p5k 100.16 vs 128.1; text differs, no loop (trigram 0.977; numeric entry); worse: decode 101.81 vs 139.66, 5K decode 98.53 vs 117.49 | `--moe-hybrid-max-fetch 1`: decode_warm 106.75 tok/s, decode 138.97 tok/s, p5k 119.08 tok/s; minRAM 4.36 GiB, maxVRAM 15.65 GiB; decode+total:p5k 128.64 vs 128.1; text identical | `--moe-hybrid-max-fetch 2`: decode_warm 109.04 tok/s, decode 142.05 tok/s, p5k 133.84 tok/s; minRAM 4.43 GiB, maxVRAM 15.65 GiB; decode+total:p5k 137.88 vs 128.1; text differs, no loop (trigram 0.972; numeric entry) | `--moe-hybrid-max-fetch 4`: decode_warm 107.94 tok/s, decode 138.89 tok/s, p5k 123.45 tok/s; minRAM 4.47 GiB, maxVRAM 15.65 GiB; decode+total:p5k 130.94 vs 128.1; text differs, no loop (trigram 0.977; numeric entry) | second run | `--moe-hybrid-max-fetch 2`: decode_warm 111.61 tok/s, decode 140.44 tok/s, p5k 133.63 tok/s; minRAM 5.4 GiB, maxVRAM 15.64 GiB; decode+total:p5k 136.99 vs 128.1; text differs, no loop (trigram 0.972; numeric entry) **kept**
- `locked-max-fetch` (safe, lossless True): `--moe-locked-max-fetch 4`: decode_warm 108.05 tok/s, decode 138.79 tok/s, p5k 132.63 tok/s; minRAM 4.44 GiB, maxVRAM 15.59 GiB; decode+total:p5k 135.68 vs 128.1; text identical | `--moe-locked-max-fetch 16`: decode_warm 106.39 tok/s, decode 138.24 tok/s, p5k 131.22 tok/s; minRAM 4.24 GiB, maxVRAM 15.59 GiB; decode+total:p5k 134.68 vs 128.1; text differs, no loop (trigram 0.985; numeric entry) | second run | `--moe-locked-max-fetch 4`: decode_warm 107.71 tok/s, decode 138.5 tok/s, p5k 132.22 tok/s; minRAM 4.41 GiB, maxVRAM 15.59 GiB; decode+total:p5k 135.32 vs 128.1; text identical **kept**

## Parallel requests

One request decodes at 139.16 tok/s. Best: **8 at once**. Not in the launch line: the context per request is your call. To use N: `--max-running-requests N --cuda-graph-max-bs N` and FT_GRAPH_MAX_BS=N.

| requests | graph bs | extra args | total tok/s | per request tok/s | one request tok/s | KV tokens | max VRAM GiB | min RAM GiB |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 |  | 242.04 | 120.79 120.88 | 139.35 | 65621 | 15.55 | 4.65 |
| 4 | 4 |  | 314.93 | 78.62 78.62 78.58 78.62 | 138.36 | 65755 | 15.51 | 4.67 |
| 8 | 8 |  | 356.93 | 44.55 44.53 44.55 44.55 44.55 44.55 44.55 44.55 | 138.82 | 65744 | 15.53 | 4.69 |
| 4 | 1 |  | 90.94 | 22.69 22.75 22.75 22.75 | 139.36 | 65755 | 15.49 | 4.73 |

## Notes

- bench profile pinned: `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json`
- no MTP draft head on disk; spec decoding skipped
- flags from the tune run of 2026-11-23 02:39 on LFM2-24B-A2B-Q4_K_M.gguf (class lfm2moe-moe): `--moe-hybrid-max-fetch 2`, `--moe-locked-max-fetch 4`
- 64K prompt loads but output breaks (needles 0/3, trigram 0.112): stepping the context down
- 47K prompt loads but output breaks (needles 0/3, trigram 0.109): stepping the context down
- context 36864 is under the goal of 65536 tokens but over the floor of 32768: usable, labeled under goal
- 8-bit KV not run: the 16-bit KV holds the context floor (32768), not the goal (65536); FT_FIT_KV8=1 runs it (lossy)
