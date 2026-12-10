# Model card: Qwopus3.8-27B-Flash-V2-GGUF-MTP-Q3_K_S.gguf

Fitted 2026-11-15 13:58 by `scripts/ft-fit.py` on RX 9070 16 GB / 31.9 GiB RAM, every run at context 65536 (--max-seq-len-override).

## Recommended launch

```
ft serve --model-path "E:\ai-models\ft-models\Jackrong_Qwopus3.8-27B-Flash-V2-GGUF\Qwopus3.8-27B-Flash-V2-GGUF-MTP-Q3_K_S.gguf" --moe-cpu-layers auto --moe-cache-size 5000 --memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --max-prefill-length 2048
```

- Decode: **34.2 tok/s** as stamped (this exact line in one run); ladder run of the same config 34.83 tok/s (MTP, not byte-identical to plain decode); plain best 28.1 tok/s
- As-stamped run (decode + 5k prompt): decode_warm 34.06 tok/s, decode 34.2 tok/s, p5k 26.0 tok/s; minRAM 3.4 GiB, maxVRAM 15.6 GiB
- Context goal 65536 tokens, floor 32768: **NOT met** (under the floor) (21504 tokens fit)

## What failed / try next / turned off

- **Worked around: not enough VRAM for the KV cache** on some loads. Try: `--embed-weights host`, a smaller quant, `--cache-type naive`, 8-bit KV (lossy).
- **Worked around: the server died during load** on 1 run(s) (exit 15). First log: `E:\freetoken-021\speedprobe\fit-qwopus38-27b-flash-q3ks-dense-r90.log`
- **Failed: context floor.** 21504 of 32768 tokens fit. Try: the 8-bit KV rescue line below (41984 tokens, lossy), `--embed-weights host`, a smaller quant, or a lower floor (`--ctx-floor`, now 32768).

## Model

- qwen35, 65 layers, None experts (None used), file 11.4 GiB (experts 0.0, dense 11.4)
- Expert tensors: {}
- KV ~64 KiB/token (bf16 estimate): 32k context ~2.0 GiB
- Vision: none
- MTP: built-in
- Size-check verdict: fused (host need 5.0 GiB text, 5.0 with vision)

## Runs

| stage | config | result |
|---|---|---|
| 4-dense | `--memory-ratio 0.90` (decode) | FAIL: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus38-27b-flash-q3ks-dense-r90.log; minRAM 4.04 GiB, maxVRAM 14.02 GiB |
| 4-dense | `--memory-ratio 0.90 --max-running-requests 1` (decode) | decode_warm 27.28 tok/s, decode 28.1 tok/s; minRAM 2.64 GiB, maxVRAM 15.56 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2` (decode) | decode_warm 33.87 tok/s, decode 34.83 tok/s; minRAM 2.78 GiB, maxVRAM 15.54 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 3` (decode) | decode_warm 31.1 tok/s, decode 31.57 tok/s; minRAM 2.55 GiB, maxVRAM 15.57 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-8-27b-flash-v2-gguf-mtp-q3-k-s.bin` (decode) | decode_warm 33.3 tok/s, decode 33.11 tok/s; minRAM 3.47 GiB, maxVRAM 15.62 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --speculative-token-map E:\freetoken-021\speedprobe\token-maps\qwopus3-8-27b-flash-v2-gguf-mtp-q3-k-s.bin` (decode) | decode_warm 33.98 tok/s, decode 33.02 tok/s; minRAM 3.61 GiB, maxVRAM 15.66 GiB |
| 5-spec | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2` (decode) | decode_warm 35.77 tok/s, decode 34.76 tok/s; minRAM 3.55 GiB, maxVRAM 15.62 GiB |
| 7-final | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --max-prefill-length 2048` (decode,p5k) | decode_warm 34.06 tok/s, decode 34.2 tok/s, p5k 26.0 tok/s; minRAM 3.4 GiB, maxVRAM 15.6 GiB |
| 8-ctx | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --max-prefill-length 2048` (decode,p20k) | decode_warm 31.25 tok/s, decode 31.91 tok/s, p20k 20.91 tok/s; minRAM 3.3 GiB, maxVRAM 15.66 GiB |
| 8-kv8 | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --max-prefill-length 2048 --kv-cache-dtype fp8_per_token_head` (decode) | decode_warm 32.21 tok/s, decode 33.13 tok/s; minRAM 3.67 GiB, maxVRAM 15.65 GiB |
| 8-ctx | `--memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --max-prefill-length 2048 --kv-cache-dtype fp8_per_token_head` (decode,p41k) | decode_warm 32.44 tok/s, decode 33.85 tok/s, p41k 16.86 tok/s; minRAM 1.86 GiB, maxVRAM 15.69 GiB |

## Context

- Confirmed context on top of the winner: **21504 tokens** (engine KV 21684 tokens; model max 262144); fill test 20K prompt, 20.91 tok/s decode at that depth

## 8-bit KV (lossy, not in the launch line)

- `--kv-cache-dtype fp8_per_token_head` on the as-stamped config: KV **42701 tokens** (16-bit: 21684), decode 33.13 tok/s (16-bit: 34.2); decode-test text worded differently (an exact-text check: different wording is expected and says nothing about accuracy).
- **Rescue line**, if you need the context more than the accuracy: 41984 tokens (confirmed by a fill test), meets the floor:

```
ft serve --model-path "E:\ai-models\ft-models\Jackrong_Qwopus3.8-27B-Flash-V2-GGUF\Qwopus3.8-27B-Flash-V2-GGUF-MTP-Q3_K_S.gguf" --moe-cpu-layers auto --moe-cache-size 5000 --memory-ratio 0.90 --max-running-requests 1 --speculative-algorithm mtp --speculative-num-steps 2 --max-prefill-length 2048 --kv-cache-dtype fp8_per_token_head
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

- dense --memory-ratio 0.90 failed: server exited (15) during load; see E:\freetoken-021\speedprobe\fit-qwopus38-27b-flash-q3ks-dense-r90.log
- close call, token map: 33.11 vs 34.83 tok/s, so both ran twice; means 33.06 vs 34.8: old kept
- token map (qwopus3-8-27b-flash-v2-gguf-mtp-q3-k-s.bin): 33.11 vs 34.83 tok/s, not kept
- flags from the tune run of 2026-11-14 06:30 on qwen38-27b_4.2bpw.gguf (class qwen35-dense): `--max-prefill-length 2048`
- context 21504 is under the floor of 32768 tokens: this config fails the context check
- 8-bit KV rescue: 41984 tokens confirmed by a fill test (16-bit: 21504); floor 32768 met; lossy, see the card
