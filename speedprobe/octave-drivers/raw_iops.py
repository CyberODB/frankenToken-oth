"""Raw random 4 KiB reads, one handle per thread, on a big file (measurement, 2026-12-10). Read-only.

Usage: python -I raw_iops.py <file> [reads] [threads,...]
Buffered reads at random 4 KiB-aligned offsets of an 11 GB file: mostly cache misses, so this is the disk at depth."""
import os
import random
import sys
import threading
import time

path = sys.argv[1]
if os.getenv("MMAP"):  # hold a read-only mapping open, as gguf.GGUFReader (np.memmap) does
    import mmap

    _mf = open(path, "rb")
    _mm = mmap.mmap(_mf.fileno(), 0, access=mmap.ACCESS_READ)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
size = os.path.getsize(path)
for i, t in enumerate(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,16,64").split(",")):
    rnd = random.Random(99 + i)
    offs = [rnd.randrange(0, size // 4096 - 1) * 4096 for _ in range(n)]
    chunks = [offs[k::t] for k in range(t)]

    def work(mine):
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_RANDOM", 0))
        try:
            for o in mine:
                os.lseek(fd, o, 0)
                os.read(fd, 4096)
        finally:
            os.close(fd)

    ths = [threading.Thread(target=work, args=(c,)) for c in chunks]
    t0 = time.perf_counter()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    dt = time.perf_counter() - t0
    print(f"threads {t}: {n} reads {dt:.2f}s = {n / dt:,.0f} IOPS", flush=True)
