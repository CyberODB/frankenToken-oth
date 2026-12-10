import json

rows = {}
for line in open("E:/freetoken-024-octave/speedprobe/results.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["name"] in ("oct-p2-bf16", "oct-p2-octave") and r.get("tests"):
        rows[r["name"]] = r  # last one wins
a, b = rows["oct-p2-bf16"], rows["oct-p2-octave"]
for t in ("decode_warm", "decode", "p5k"):
    ta, tb = a["tests"][t]["text"], b["tests"][t]["text"]
    n = 0
    while n < min(len(ta), len(tb)) and ta[n] == tb[n]:
        n += 1
    print(f"== {t}: bf16 {len(ta)} chars, octave {len(tb)} chars, identical prefix {n} chars, same={ta == tb}")
    print("   trigram", a["tests"][t].get("trigram_ratio"), b["tests"][t].get("trigram_ratio"))
    print("   bf16  :", repr(ta[max(0, n - 60):n + 200]))
    print("   octave:", repr(tb[max(0, n - 60):n + 200]))
print("p5k octave tail:", repr(b["tests"]["p5k"]["text"][-300:]))
