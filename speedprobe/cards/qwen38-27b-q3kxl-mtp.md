# Model card: Qwen3.8-27B-GGUF-UD-Q3_K_XL.gguf

Fitted 2026-11-14 14:33 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, engine default context (no --ctx).

## Recommended launch

```
ft serve --model-path "E:/ai-models/ft-models/unsloth_Qwen3.8-27B-GGUF/Qwen3.8-27B-GGUF-UD-Q3_K_XL.gguf" --moe-cpu-layers auto --moe-cache-size 5000 --memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048 --mm-disable vision
```

- Decode: **46.93 tok/s** as stamped (this exact line in one run); ladder run of the same config 47.44 tok/s (MTP, not byte-identical to plain decode); plain best 28.53 tok/s
- As-stamped run (decode + 5k prompt): decode 46.93 tok/s, p5k None tok/s; minRAM 3.13 GiB, maxVRAM 15.72 GiB
- Context floor 65536 tokens: **NOT met** (3072 tokens fit)

## What failed / try next / turned off

- **Worked around: not enough VRAM for the KV cache** on some loads. Try: `--embed-weights host`, a smaller quant, `--cache-type naive`, 8-bit KV (lossy).
- **Worked around: the server died during load** on 4 run(s) (exit 15). First log: `E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90.log`
- **Turned off: vision.** It does not fit with this config; `--mm-disable vision` is in the launch line. Try: fewer expert slots or a lower ratio to make room, if you need it.
- **Failed: context floor.** 3072 of 65536 tokens fit. Try: the 8-bit KV rescue line below (7168 tokens, lossy), `--embed-weights host`, or a lower floor (`--ctx-floor`, now 65536).

## Model

- qwen35, 65 layers, None experts (None used), file 12.23 GiB (experts 0.0, dense 12.23)
- Expert tensors: {}
- KV ~64 KiB/token (bf16 estimate): 32k context ~2.0 GiB
- Vision: mmproj-F16.gguf (0.86 GiB)
- MTP: built-in
- Size-check verdict: hybrid (host need 5.0 GiB text, 5.86 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-dense | `--memory-ratio 0.90` (decode) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90.log; minRAM 4.89 GiB, maxVRAM 14.04 GiB |
| 4-dense | `--memory-ratio 0.90 --max-running-requests 1` (decode) | decode 28.53 tok/s; minRAM 3.6 GiB, maxVRAM 15.72 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2` (decode) | decode 44.32 tok/s; minRAM 3.09 GiB, maxVRAM 15.68 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3` (decode) | decode 46.19 tok/s; minRAM 3.19 GiB, maxVRAM 15.68 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 4` (decode) | decode 39.89 tok/s; minRAM 3.06 GiB, maxVRAM 15.66 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin` (decode) | decode 47.44 tok/s; minRAM 3.2 GiB, maxVRAM 15.68 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin` (decode) | decode 47.19 tok/s; minRAM 3.14 GiB, maxVRAM 15.67 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3` (decode) | decode 45.14 tok/s; minRAM 3.15 GiB, maxVRAM 15.66 GiB |
| 7-final | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048` +vision (decode,p5k) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90-mr1-mtp3-tmap-final0-vis.log; minRAM 1.25 GiB, maxVRAM 15.54 GiB |
| 7-final | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048` +vision (decode,p5k) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90-mr1-mtp3-tmap-final1-vis.log; minRAM 1.16 GiB, maxVRAM 15.5 GiB |
| 7-final | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048` +vision (decode,p5k) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90-mr1-mtp3-tmap-final2-vis.log; minRAM 1.03 GiB, maxVRAM 15.52 GiB |
| 7-final | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048` (decode,p5k) | decode 46.93 tok/s, p5k None tok/s; minRAM 3.13 GiB, maxVRAM 15.72 GiB |
| 8-ctx | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048` (decode,p2k) | decode 45.93 tok/s, p2k 36.84 tok/s; minRAM 3.2 GiB, maxVRAM 15.67 GiB |
| 8-kv8 | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048 --kv-cache-dtype fp8_per_token_head` (decode) | decode 44.03 tok/s; minRAM 3.59 GiB, maxVRAM 15.65 GiB |
| 8-ctx | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048 --kv-cache-dtype fp8_per_token_head` (decode,p6k) | decode 43.11 tok/s, p6k 20.92 tok/s; minRAM 3.13 GiB, maxVRAM 15.66 GiB |

## Context

- Confirmed context on top of the winner: **3072 tokens** (engine KV 3849 tokens; model max 262144); fill test 2K prompt, 36.84 tok/s decode at that depth

## 8-bit KV (lossy, not in the launch line)

- `--kv-cache-dtype fp8_per_token_head` on the as-stamped config: KV **7580 tokens** (16-bit: 3849), decode 44.03 tok/s (16-bit: 46.93); decode-test text worded differently (an exact-text check: different wording is expected and says nothing about accuracy).
- **Rescue line**, if you need the context more than the accuracy: 7168 tokens (confirmed by a fill test), still under the floor:

```
ft serve --model-path "E:/ai-models/ft-models/unsloth_Qwen3.8-27B-GGUF/Qwen3.8-27B-GGUF-UD-Q3_K_XL.gguf" --moe-cpu-layers auto --moe-cache-size 5000 --memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048 --kv-cache-dtype fp8_per_token_head
```

- Measured cost (ctx_rot, 35B distill, 2026-11-14): 8K 7/10 vs 9/10 at 16-bit (paraphrase decoys and a count), and one hang in a 30K prefill. Use it when the 16-bit context is too short, not by default.

Flags below come from the tune run of 2026-11-14 06:30 on qwen38-27b_4.2bpw.gguf (class qwen35-dense); this fit only ran them in the as-stamped run.

## Flags

- `prefill-chunk` (safe, lossless True): `--max-prefill-length 2048`: decode 33.65 tok/s, p5k 33.05 tok/s; minRAM 2.07 GiB, maxVRAM 15.69 GiB; prefill:p5k 362.4 vs 193.5; text identical | `--max-prefill-length 4096`: decode 33.67 tok/s, p5k 33.06 tok/s; minRAM 1.72 GiB, maxVRAM 15.69 GiB; prefill:p5k 229.6 vs 193.5; text identical | second run | `--max-prefill-length 2048`: decode 33.76 tok/s, p5k 33.28 tok/s; minRAM 2.18 GiB, maxVRAM 15.69 GiB; prefill:p5k 357.2 vs 193.5; text identical **kept**

## Parallel requests

One request decodes at 33.66 tok/s. Best: **2 at once**. Not in the launch line: the context per request is your call. To use N: `--max-running-requests N --cuda-graph-max-bs N` and FT_GRAPH_MAX_BS=N.

| requests | graph bs | extra args | total tok/s | per request tok/s | one request tok/s | KV tokens | max VRAM GiB | min RAM GiB |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 |  | 60.11 | 30.01 30.0 | 33.79 | 9053 | 15.68 | 2.37 |
| 4 | 4 |  | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-4 |  |  |  | 12.37 | 3.54 |
| 4 | 1 |  | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-4 |  |  |  | 12.52 | 3.86 |

## Notes

- dense --memory-ratio 0.90 failed: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90.log
- close call, token map: 47.44 vs 46.19 tok/s, so both ran twice; means 47.31 vs 45.66: new kept
- token map (qwen3-8-27b-gguf-ud-q3-k-xl.bin): 47.44 vs 46.19 tok/s, kept
- flags from the tune run of 2026-11-14 06:30 on qwen38-27b_4.2bpw.gguf (class qwen35-dense): `--max-prefill-length 2048`
- as-stamped run with vision at --memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048 (context 262144) failed: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90-mr1-mtp3-tmap-final0-vis.log
- as-stamped run with vision at --memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048 (context 196608) failed: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90-mr1-mtp3-tmap-final1-vis.log
- as-stamped run with vision at --memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwen3-8-27b-gguf-ud-q3-k-xl.bin --max-prefill-length 2048 (context 147456) failed: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwen38-27b-q3kxl-mtp-dense-r90-mr1-mtp3-tmap-final2-vis.log
- vision does not fit with this config: launch with --mm-disable vision
- context 3072 is under the floor of 65536 tokens: this config does not meet the goal
- 8-bit KV rescue: 7168 tokens confirmed by a fill test (16-bit: 3072); floor 65536 still missed; lossy, see the card
