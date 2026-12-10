"""Random 4 KiB NO_BUFFERING+OVERLAPPED reads, as _row_store does them, shared vs per-thread handle (measurement, 2026-12-10).

Usage: python -I win_direct_iops.py <file> [reads] [threads]
Read-only. NO_BUFFERING bypasses the file cache, so every read hits the disk."""
import ctypes
import ctypes.wintypes as wt
import os
import random
import sys
import threading
import time

if os.getenv("WITH_TORCH"):  # does the ROCm runtime in-process change disk depth?
    import torch

    torch.zeros(1, device="cuda")
if os.getenv("IMPORT"):  # bisect: which engine import slows this process's disk reads?
    import importlib

    sys.path.insert(0, "E:/freetoken-024-octave/python")
    for _m in os.environ["IMPORT"].split(","):
        importlib.import_module(_m)

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
GENERIC_READ, OPEN_EXISTING = 0x80000000, 3
NO_BUF, OVERLAPPED_F = 0x20000000, 0x40000000
SHARE = 1 | 2 | 4


class OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]


k32.CreateFileW.restype = wt.HANDLE
k32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
k32.CreateEventW.restype = wt.HANDLE
k32.CreateEventW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
k32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.c_void_p, ctypes.POINTER(OVERLAPPED)]
k32.GetOverlappedResult.argtypes = [wt.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(wt.DWORD), wt.BOOL]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
k32.CloseHandle.argtypes = [wt.HANDLE]


def open_h(path):
    extra = int(os.getenv("EXTRA_FLAGS", "0"), 0)  # e.g. 0x80 = FILE_ATTRIBUTE_NORMAL, as _row_store passes
    h = k32.CreateFileW(path, GENERIC_READ, SHARE, None, OPEN_EXISTING, NO_BUF | OVERLAPPED_F | extra, None)
    if h in (None, wt.HANDLE(-1).value):
        raise OSError(ctypes.get_last_error())
    return h


SLAB = None
if os.getenv("SLAB"):  # one shared 64 x 8 KiB allocation sliced per thread, like RowStore's bounce_
    SLAB = ctypes.create_string_buffer(64 * 8192 + 4096)
    SLAB_BASE = (ctypes.addressof(SLAB) + 4095) & ~4095
_slot = [0]
_slot_lock = threading.Lock()


def work(h_shared, path, offs):
    h = h_shared or open_h(path)
    ev = k32.CreateEventW(None, True, False, None)
    if SLAB is not None:
        with _slot_lock:
            buf = SLAB_BASE + _slot[0] * 8192
            _slot[0] = (_slot[0] + 1) % 64
    else:
        buf = k32.VirtualAlloc(None, 4096, 0x3000, 4)  # page-aligned
    got = wt.DWORD()
    for o in offs:
        ov = OVERLAPPED(None, None, o & 0xFFFFFFFF, o >> 32, ev)
        if not k32.ReadFile(h, buf, 4096, None, ctypes.byref(ov)) and ctypes.get_last_error() != 997:
            raise OSError(ctypes.get_last_error())
        if not k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(got), True):
            raise OSError(ctypes.get_last_error())
    if not h_shared:
        k32.CloseHandle(h)


path = sys.argv[1]
if os.getenv("MMAP"):  # hold a read-only mapping of the file open, as gguf.GGUFReader (np.memmap) does
    import mmap

    _mf = open(path, "rb")
    _mm = mmap.mmap(_mf.fileno(), 0, access=mmap.ACCESS_READ)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
t = int(sys.argv[3]) if len(sys.argv) > 3 else 16
size = os.path.getsize(path)
for i, mode in enumerate(("shared handle", "handle per thread", "shared handle")):
    rnd = random.Random(7 + i)
    if os.getenv("ROWS"):  # offsets as _row_store makes them: PLE row id -> page holding it
        offs = [((192 + rnd.randrange(0, 160003584) * 72) & ~4095) for _ in range(n)]
    else:
        offs = [rnd.randrange(0, size // 4096 - 1) * 4096 for _ in range(n)]
    shared = open_h(path) if mode == "shared handle" else None
    ths = [threading.Thread(target=work, args=(shared, path, offs[k::t])) for k in range(t)]
    t0 = time.perf_counter()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    dt = time.perf_counter() - t0
    print(f"[{i + 1}/3] {mode}, {t} threads: {n} reads {dt:.2f}s = {n / dt:,.0f} IOPS", flush=True)
    if shared:
        k32.CloseHandle(shared)
