"""Octave live test (2026-12-06, claude-code/claude-opus-5-5): against the RUNNING daemon engine (port arg, default 1917),
the live card (Octave, 204800 ctx). Reuses ft-speedprobe.py helpers. Tests: decode, r30k (same prefix twice: cold then
warm, TTFT drop = prefix cache hit), a30k (turn 2 = turn 1 + answer + new question, as Hermes grows a chat), n190k
(3 needles near full context). Prints X/N + ETA. Results appended to speedprobe/results.jsonl as name oct-live-200k."""
import importlib.util, json, os, re, sys, time

TREE = r"E:\freetoken-024-octave"
spec = importlib.util.spec_from_file_location("sp", os.path.join(TREE, "scripts", "ft-speedprobe.py"))
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
port = int(sys.argv[1]) if len(sys.argv) > 1 else 1917
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
Q = sp.REUSE_Q

steps = [("decode", "warm"), ("decode", "run"), ("r30k", "cold"), ("r30k", "run"), ("a30k", "cold"), ("a30k", "run"),
         ("n190k", "run")]
if only:  # any decode / rNk / aNk / nNk list, e.g. "r5k,r15k"
    steps = [s for t in only for s in ([(t, "run")] if t[0] == "n" else [(t, "warm"), (t, "run")] if t == "decode" else [(t, "cold"), (t, "run")])]
res = {"name": "oct-live-200k", "when": time.strftime("%Y-%m-%d %H:%M"), "port": port, "tests": {}}
pref, turn = {}, {}
t_all = time.time()
for i, (t, kind) in enumerate(steps, 1):
    done = i - 1
    eta = "" if not done else f", ETA ~{(time.time() - t_all) / done * (len(steps) - done) / 60:.0f} min (n190k is longest)"
    print(f"[{i}/{len(steps)}] {t} {kind} (elapsed {(time.time() - t_all) / 60:.1f} min{eta}) ...", flush=True)
    codes, mt = None, 64
    if t == "decode":
        prompt, mt = sp.ESSAY, 512
    elif t[0] in "ra":
        n = int(t[1:-1]) * 1000
        if t not in pref:
            pref[t] = sp.fit_prompt(port, n).rsplit("\n\n", 1)[0]
        if t[0] == "a" and kind == "run":
            u1, a1 = turn[t]
            prompt = [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}, {"role": "user", "content": Q[1].strip()}]
        else:
            prompt = pref[t] + Q[0 if kind == "cold" else 1]
    else:
        prompt, codes = sp.fit_needles(port, int(t[1:-1]) * 1000)
        mt = 80
    r = sp.chat(port, prompt, mt, timeout=1800)
    r["trigram_ratio"] = sp.trigram_ratio(r["text"])
    if kind == "cold":
        turn[t] = (prompt, r["text"])
    if codes:
        flat = re.sub(r"[^0-9]", "", r["text"])
        r.update(needles=len(codes), needles_found=sum(c.replace("-", "") in flat for _, c in codes), needle_codes=codes)
    for k in ("t_first", "t_last", "t_end"):
        r.pop(k, None)
    res["tests"][t if kind == "run" else f"{t}_{kind}"] = r
    extra = f" needles {r['needles_found']}/{r['needles']}" if codes else ""
    print(f"   prompt {r['prompt_tokens']} ttft {r['ttft_s']}s prefill {r['prefill_tps']} tok/s decode {r['decode_tps']} tok/s"
          f" ({r['gen_tokens']} tok) trigram {r['trigram_ratio']}{extra}", flush=True)
with open(os.path.join(TREE, "speedprobe", "results.jsonl"), "a", encoding="utf-8") as f:
    f.write(json.dumps(res) + "\n")
print(f"all done in {(time.time() - t_all) / 60:.1f} min", flush=True)
