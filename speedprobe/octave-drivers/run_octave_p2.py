"""Octave phase 2 check (2026-12-05, claude-code): bf16 vs --kv-cache-dtype octave on the octave-port worktree.
Temp-0 text + decode/p5k tok/s. One at a time; prints X/N + ETA. Results: E:\\freetoken-024-octave\\speedprobe\\results.jsonl."""
import subprocess, sys, time

TREE = r"E:\freetoken-024-octave"
MODEL = r"E:\ai-hot\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"
PROF = "--moe-bench-profile E:/freetoken-024/speedprobe/benchbw/benchbw-iq2m.json --text-model-only"
COMMON = "--moe-strategy hybrid --memory-ratio 0.80 --max-running-requests 1"
FIXED = f"--max-seq-len-override 65536 {COMMON} --num-tokens 73728 {PROF}"

RUNS = [
    ("oct-p2-bf16", FIXED),
    ("oct-p2-octave", FIXED + " --kv-cache-dtype octave"),
]
only = set(sys.argv[1:])
runs = [r for r in RUNS if not only or r[0] in only]
t_all = time.time()
for i, (name, args) in enumerate(runs, 1):
    done = i - 1
    eta = "" if not done else f", ETA {(time.time() - t_all) / done * (len(runs) - done) / 60:.0f} min"
    print(f"[{i}/{len(runs)}] {name}{eta}", flush=True)
    t0 = time.time()
    cmd = [sys.executable, "-u", TREE + r"\scripts\ft-speedprobe.py", name, "--model", MODEL,
           "--tests", "decode,p5k", "--args=" + args]
    rc = subprocess.call(cmd)
    print(f"[{i}/{len(runs)}] {name} exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
print(f"all done in {(time.time() - t_all) / 60:.1f} min", flush=True)
