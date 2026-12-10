import json

rows = {}
for line in open("E:/freetoken-024-octave/speedprobe/results.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["name"] in ("oct-p2-bf16", "oct-p2-octave") and r.get("tests"):
        rows[r["name"]] = r
a, b = rows["oct-p2-bf16"]["tests"], rows["oct-p2-octave"]["tests"]


def pre(x, y):
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n


T = lambda d, k: d[k]["text"]
pairs = [
    ("bf16 warm vs bf16 run", T(a, "decode_warm"), T(a, "decode")),
    ("oct warm vs oct run", T(b, "decode_warm"), T(b, "decode")),
    ("oct warm vs bf16 run", T(b, "decode_warm"), T(a, "decode")),
    ("oct run vs bf16 run", T(b, "decode"), T(a, "decode")),
    ("oct warm vs bf16 warm", T(b, "decode_warm"), T(a, "decode_warm")),
    ("oct run vs bf16 warm", T(b, "decode"), T(a, "decode_warm")),
]
for name, x, y in pairs:
    print(f"{name:24s} identical prefix {pre(x, y)} chars")
print("p5k prompt tokens", a["p5k"]["prompt_tokens"], b["p5k"]["prompt_tokens"])
