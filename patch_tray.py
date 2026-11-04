"""Make labelled copies of freetoken-desktop.exe: recoloured 32x32 window/tray icon + tooltip text.
Length-preserving byte patches only. The original exe is never written."""
import os, sys
from PIL import Image
import io

D = os.path.join(os.environ["LOCALAPPDATA"], "FreeToken Desktop")
SRC = os.path.join(D, "freetoken-desktop.exe")
b = open(SRC, "rb").read()

ICON_PNG = (0x124bc40, 998)          # 32x32 PNG copy of the icon
RAW_OFF = 0xf3d8e0                   # same icon as raw RGBA (Tauri default window icon)
OLD = b"mainFreeToken Desktop"       # tray/window id + title candidate
assert b.count(OLD) == 1, b.count(OLD)
TAIL_IMM = 0x3a3cdf + 10             # file offset of the 'p' immediate (desktop v0.2.0-beta.25)

im = Image.open(io.BytesIO(b[ICON_PNG[0]:ICON_PNG[0] + ICON_PNG[1]])).convert("RGBA")
raw = im.tobytes()
assert b[RAW_OFF:RAW_OFF + len(raw)] == raw

VARIANTS = {
    "freetoken-desktop-rocm.exe": (b"FT ROCm fork 0.20", (220, 40, 40)),
    "freetoken-desktop-test.exe": (b"FT ROCm TEST 0.21", (255, 170, 0)),
}

for name, (label, rgb) in VARIANTS.items():
    assert len(label) == len(b"FreeToken Desktop")
    px = bytearray(raw)
    for i in range(0, len(px), 4):
        if px[i + 3]:
            lum = (px[i] * 30 + px[i + 1] * 59 + px[i + 2] * 11) // 100
            for k in range(3):
                px[i + k] = min(255, rgb[k] * (64 + lum) // 255)
    out = bytearray(b)
    out[RAW_OFF:RAW_OFF + len(px)] = px
    o = out.find(OLD)
    out[o + 4:o + 4 + len(label)] = label
    # The tooltip String is built as a 16-byte movups from that literal plus
    # `mov byte [rax+0x10], 'p'` (the 17th char). Patch that immediate too (found by find_tail.py).
    assert out[TAIL_IMM - 3:TAIL_IMM + 1] == b"\xc6\x40\x10p", out[TAIL_IMM - 3:TAIL_IMM + 1]
    out[TAIL_IMM] = label[16]
    dst = os.path.join(D, name)
    open(dst, "wb").write(out)
    print("wrote", dst, len(out))
