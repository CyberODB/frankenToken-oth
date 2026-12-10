import json

rows = {}
for line in open("E:/freetoken-024-octave/speedprobe/results.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["name"].startswith("oct-p3-") and r.get("tests"):
        rows[r["name"]] = r
names = ["oct-p3-bf16", "oct-p3-fp8", "oct-p3-octave"]
keys = ["decode_warm", "decode", "p5k", "p5000", "p25k", "p45k", "n5k", "n25k", "n45k"]
for n in names:
    t = rows[n]["tests"]
    print("==", n)
    for k in keys:
        d = t.get(k)
        if not d:
            print(f"  {k}: missing")
            continue
        keep = {x: d.get(x) for x in ("prompt_tokens", "prefill_tps", "decode_tps", "decode_rest_tps", "trigram_ratio", "needles", "needle_hits", "recall", "error")}
        keep = {a: (round(b, 2) if isinstance(b, float) else b) for a, b in keep.items() if b is not None}
        print(f"  {k}: {keep}")
    print("  extra keys in decode:", sorted(t["decode"].keys()))


def pre(x, y):
    i = 0
    while i < min(len(x), len(y)) and x[i] == y[i]:
        i += 1
    return i


T = {n: rows[n]["tests"] for n in names}
b = T["oct-p3-bf16"]
print("bf16 warm vs run", pre(b["decode_warm"]["text"], b["decode"]["text"]))
for n in names[1:]:
    for k in ("decode_warm", "decode"):
        print(n, k, "vs bf16 run", pre(T[n][k]["text"], b["decode"]["text"]), "vs bf16 warm", pre(T[n][k]["text"], b["decode_warm"]["text"]))
for n in names:
    for k in ("n5k", "n25k", "n45k"):
        d = T[n].get(k)
        if d:
            print(n, k, repr(d["text"][:160]))
