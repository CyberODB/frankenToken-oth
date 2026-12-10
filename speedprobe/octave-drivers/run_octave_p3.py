"""Octave phase 3 (2026-12-06, claude-code): bf16 vs fp8_per_token_head vs octave, KV fills r0.80 (no --num-tokens),
so the server log's "Allocating N tokens" line = max context. Tests: decode, p5k twice (p5k + p5000), p25k, p45k,
needles at 5k/25k/45k. One at a time; prints X/N + ETA. Results: E:\\freetoken-024-octave\\speedprobe\\results.jsonl."""
import subprocess, sys, time

TREE = r"E:\freetoken-024-octave"
MODEL = r"E:\ai-hot\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"
PROF = "--moe-bench-profile E:/freetoken-024/speedprobe/benchbw/benchbw-iq2m.json --text-model-only"
COMMON = "--moe-strategy hybrid --memory-ratio 0.80 --max-running-requests 1"
FILL = f"--max-seq-len-override 262144 {COMMON} {PROF}"
TESTS = "decode,p5k,p5000,p25k,p45k,n5k,n25k,n45k"

RUNS = [
    ("oct-p3-bf16", FILL),
    ("oct-p3-fp8", FILL + " --kv-cache-dtype fp8_per_token_head"),
    ("oct-p3-octave", FILL + " --kv-cache-dtype octave"),
]
only = set(sys.argv[1:])
runs = [r for r in RUNS if not only or r[0] in only]
t_all = time.time()
for i, (name, args) in enumerate(runs, 1):
    done = i - 1
    eta = "" if not done else f", ETA {(time.time() - t_all) / done * (len(runs) - done) / 60:.0f} min"
    print(f"[{i}/{len(runs)}] {name} (elapsed {(time.time() - t_all) / 60:.1f} min{eta})", flush=True)
    t0 = time.time()
    cmd = [sys.executable, "-u", TREE + r"\scripts\ft-speedprobe.py", name, "--model", MODEL,
           "--tests", TESTS, "--args=" + args]
    rc = subprocess.call(cmd)
    print(f"[{i}/{len(runs)}] {name} exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
print(f"all done in {(time.time() - t_all) / 60:.1f} min", flush=True)
