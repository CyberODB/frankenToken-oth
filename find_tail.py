import struct, os, sys
p = os.path.join(os.environ["LOCALAPPDATA"], "FreeToken Desktop", "freetoken-desktop.exe")
b = open(p, "rb").read()
pe = struct.unpack_from("<I", b, 0x3c)[0]
nsec = struct.unpack_from("<H", b, pe + 6)[0]
optsz = struct.unpack_from("<H", b, pe + 20)[0]
secs = []
for i in range(nsec):
    o = pe + 24 + optsz + i * 40
    name = b[o:o + 8].rstrip(b"\0").decode()
    vsz, va, rsz, raw = struct.unpack_from("<IIII", b, o + 8)
    secs.append((name, va, raw, rsz))
def off2rva(off):
    for n, va, raw, rsz in secs:
        if raw <= off < raw + rsz:
            return va + off - raw
target = off2rva(b.find(b"mainFreeToken Desktop") + 4)
print("sections", [(n, hex(va), hex(raw)) for n, va, raw, _ in secs], "target rva", hex(target))
text = next(s for s in secs if s[0] == ".text")
_, va, raw, rsz = text
for i in range(raw, raw + rsz - 4):
    d = struct.unpack_from("<i", b, i)[0]
    if va + (i - raw) + 4 + d == target:
        ctx = b[i - 4:i + 40]
        print(hex(i), b[i - 4:i].hex(), "| after:", ctx[8:].hex(" "))
