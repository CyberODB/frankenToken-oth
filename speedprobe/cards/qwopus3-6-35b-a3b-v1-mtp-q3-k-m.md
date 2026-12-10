# Model card: Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M.gguf

Fitted 2026-11-23 02:32 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, every run at context 65536 (--max-seq-len-override).

## Recommended launch

```
ft serve --model-path "E:/ai-models/ft-models/Jackrong_Qwopus3.6-35B-A3B-v1-MTP-GGUF/Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M.gguf" --moe-cpu-layers auto --moe-strategy hybrid --memory-ratio 0.80 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json --mm-disable vision
```

Fitted with FREETOKEN_DESKTOP_RESERVE_GB=auto on every run (VRAM held back for the desktop); serve with the same value.

- Decode: **130.97 tok/s** as stamped (this exact line in one run); ladder run of the same config 125.0 tok/s (MTP, not byte-identical to plain decode); plain best 92.95 tok/s
- As-stamped run (decode + 5k prompt): decode_warm 107.69 tok/s, decode 130.97 tok/s, p5k 119.16 tok/s; minRAM 2.81 GiB, maxVRAM 13.72 GiB
- Context goal 65536 tokens, floor 32768: **met** (81920 tokens fit)

## What failed / try next / turned off

- **Worked around: host RAM ran low** (the guard stopped a run). Try: close other apps, turn off vision (`--mm-disable vision`), `--max-running-requests 1`.
- **Worked around: not enough VRAM for the KV cache** on some loads. Try: `--max-running-requests 1`, `--cache-type naive`, 8-bit KV (lossy).
- **Worked around: the server died during load** on 1 run(s) (exit 15). First log: `E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-mtp2-tmap-s4000-final2-vis.log`
- **Turned off: vision.** It does not fit with this config; `--mm-disable vision` is in the launch line. Try: fewer expert slots or a lower ratio to make room, if you need it.

## Model

- qwen35moe, 41 layers, 256 experts (8 used), file 15.98 GiB (experts 14.64, dense 1.34)
- Expert tensors: {'Q5_K': 2, 'Q3_K': 82, 'Q4_K': 39}
- KV ~20 KiB/token (bf16 estimate): 32k context ~0.625 GiB
- Vision: mmproj-F32.gguf (0.84 GiB)
- MTP: built-in
- Size-check verdict: tight (host need 19.64 GiB text, 20.48 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 86.13 tok/s, decode 92.95 tok/s; minRAM 2.5 GiB, maxVRAM 13.05 GiB |
| 4-ratio | `--moe-strategy hybrid --memory-ratio 0.85 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 86.1 tok/s, decode 92.66 tok/s; minRAM 2.45 GiB, maxVRAM 13.76 GiB |
| 5-spec | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 101.64 tok/s, decode 131.8 tok/s; minRAM 2.04 GiB, maxVRAM 13.09 GiB |
| 5-spec | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 3` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 90.28 tok/s, decode 113.34 tok/s; minRAM 2.03 GiB, maxVRAM 13.11 GiB |
| 5-spec | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 105.05 tok/s, decode 138.3 tok/s; minRAM 1.98 GiB, maxVRAM 13.09 GiB |
| 5-spec | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 107.06 tok/s, decode 138.64 tok/s; minRAM 2.15 GiB, maxVRAM 13.09 GiB |
| 5-spec | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode) | decode_warm 100.98 tok/s, decode 132.43 tok/s; minRAM 2.14 GiB, maxVRAM 13.09 GiB |
| 6-slots | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 100.95 tok/s, decode 134.65 tok/s, p5k 115.57 tok/s; minRAM 1.46 GiB, maxVRAM 13.7 GiB |
| 6-slots | `--moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 98.8 tok/s, decode 125.0 tok/s, p5k 110.64 tok/s; minRAM 1.86 GiB, maxVRAM 13.72 GiB |
| 7-final | `--moe-strategy hybrid --memory-ratio 0.80 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` +vision {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | FAIL: available RAM 0.34 GiB under 0.7 -> The guard stopped it: host RAM ran critically low. Try: close big apps, lower the context or KV, or a smaller quant.; minRAM 0.34 GiB, maxVRAM 12.88 GiB |
| 7-final | `--moe-strategy hybrid --memory-ratio 0.75 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` +vision {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | FAIL: available RAM 0.19 GiB under 0.7 -> The guard stopped it: host RAM ran critically low. Try: close big apps, lower the context or KV, or a smaller quant.; minRAM 0.19 GiB, maxVRAM 12.2 GiB |
| 7-final | `--moe-strategy hybrid --memory-ratio 0.70 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` +vision {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-mtp2-tmap-s4000-final2-vis.log; minRAM 5.56 GiB, maxVRAM 9.85 GiB |
| 7-final | `--moe-strategy hybrid --memory-ratio 0.80 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p5k) | decode_warm 107.69 tok/s, decode 130.97 tok/s, p5k 119.16 tok/s; minRAM 2.81 GiB, maxVRAM 13.72 GiB |
| 8-ctx | `--moe-strategy hybrid --memory-ratio 0.80 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json` {'FREETOKEN_DESKTOP_RESERVE_GB': 'auto'} (decode,p81k,n81k) | decode_warm 106.71 tok/s, decode 129.53 tok/s, p81k 87.97 tok/s, n81k 52.67 tok/s; minRAM 1.13 GiB, maxVRAM 14.11 GiB |

## Context

- Confirmed context on top of the winner: **81920 tokens** (engine KV 82735 tokens; model max 262144); fill test 81K prompt, 87.97 tok/s decode at that depth

## Expert slots against context

Picked **4000 slots** (the fastest count that holds the goal of 65536 KV tokens). Loaded at context 262144.

| slots | decode tok/s | 5K prefill tok/s | KV tokens | max VRAM GiB |
|---|---|---|---|---|
| 5000 | 134.65 | 2187.9 | 15123 | 13.7 |
| 4000 | 125.0 | 2325.8 | 82149 | 13.72 |

Flags below come from the tune run of 2026-11-23 02:04 on Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M.gguf (class qwen35moe-moe); this fit only ran them in the as-stamped run.

## Flags

- `locked-fetch` (safe, lossless True): `--moe-locked-fetch 0`: FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-lockedfetch-0.log; minRAM 8.71 GiB, maxVRAM 3.13 GiB | `--moe-locked-fetch 0.15`: decode_warm 71.38 tok/s, decode 79.63 tok/s, p5k 72.94 tok/s; minRAM 2.5 GiB, maxVRAM 13.66 GiB; decode+total:p5k 76.21 vs 89.85; text differs, no loop (trigram 0.98; numeric entry); worse: decode 79.63 vs 92.03, 5K decode 72.94 vs 87.72 | `--moe-locked-fetch 0.33`: decode_warm 86.99 tok/s, decode 96.6 tok/s, p5k 91.71 tok/s; minRAM 2.85 GiB, maxVRAM 13.66 GiB; decode+total:p5k 94.12 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) | second run | `--moe-locked-fetch 0.33`: decode_warm 86.76 tok/s, decode 96.52 tok/s, p5k 90.28 tok/s; minRAM 2.9 GiB, maxVRAM 13.66 GiB; decode+total:p5k 93.35 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) **kept**
- `bench-profile` (safe, lossless True): `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json`: decode_warm 86.89 tok/s, decode 97.76 tok/s, p5k 91.6 tok/s; minRAM 2.82 GiB, maxVRAM 13.66 GiB; decode+total:p5k 94.63 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) | second run | `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json`: decode_warm 86.46 tok/s, decode 98.05 tok/s, p5k 91.22 tok/s; minRAM 2.79 GiB, maxVRAM 13.66 GiB; decode+total:p5k 94.57 vs 89.85; text differs, no loop (trigram 0.995; numeric entry) **kept**

## Parallel requests

One request decodes at 93.07 tok/s. Best: **4 at once**. Not in the launch line: the context per request is your call. To use N: `--max-running-requests N --cuda-graph-max-bs N` and FT_GRAPH_MAX_BS=N.

| requests | graph bs | extra args | total tok/s | per request tok/s | one request tok/s | KV tokens | max VRAM GiB | min RAM GiB |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 |  | 174.21 | 87.01 86.94 | 92.87 | 87851 | 13.02 | 2.46 |
| 4 | 4 |  | 233.3 | 58.24 58.24 58.24 58.21 | 92.43 | 50123 | 13.05 | 2.55 |
| 8 | 8 |  | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35 |  |  |  | 10.24 | 8.31 |
| 4 | 1 |  | 54.3 | 13.58 13.55 13.58 13.58 | 92.9 | 50123 | 13.01 | 2.43 |

## Notes

- bench profile pinned: `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json`
- close call, token map: 138.3 vs 131.8 tok/s, so both ran twice; means 138.47 vs 132.12: new kept
- token map (qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin): 138.3 vs 131.8 tok/s, kept
- slot sweep: 4000 slots hold the goal (82149 KV tokens) at 125.0 tok/s; 5000 slots held 15123 at 134.65
- flags from the tune run of 2026-11-23 02:04 on Qwopus3.6-35B-A3B-v1-MTP-Q3_K_M.gguf (class qwen35moe-moe): `--moe-locked-fetch 0.33`, `--moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json`
- as-stamped run with vision at --moe-strategy hybrid --memory-ratio 0.80 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json (context 262144) failed: available RAM 0.34 GiB under 0.7 -> The guard stopped it: host RAM ran critically low. Try: close big apps, lower the context or KV, or a smaller quant.
- as-stamped run with vision at --moe-strategy hybrid --memory-ratio 0.75 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json (context 262144) failed: available RAM 0.19 GiB under 0.7 -> The guard stopped it: host RAM ran critically low. Try: close big apps, lower the context or KV, or a smaller quant.
- as-stamped run with vision at --moe-strategy hybrid --memory-ratio 0.70 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-614c6444.json --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-6-35b-a3b-v1-mtp-q3-k-m.bin --moe-cache-size 4000 --moe-locked-fetch 0.33 --moe-bench-profile E:\freetoken-021\speedprobe\benchbw\benchbw-5b101c80.json (context 262144) failed: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus3-6-35b-a3b-v1-mtp-q3-k-m-hybrid-r80-mtp2-tmap-s4000-final2-vis.log
- vision does not fit with this config: launch with --mm-disable vision
- 8-bit KV not run: the 16-bit KV holds the context floor
