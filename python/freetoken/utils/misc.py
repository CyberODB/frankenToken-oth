from __future__ import annotations


def call_if_main(name: str = "__main__", discard: bool | None = None):
    """Decorator to ensure a function will call when the script is run as main."""
    if name != "__main__":
        discard = False if discard is None else discard
        if discard:
            return lambda _: None
        else:
            return lambda f: f
    else:
        discard = True if discard is None else discard
        if discard:
            return lambda f: (f() or True) and None
        else:
            return lambda f: (f() and None) or f


def div_even(a: int, b: int, allow_replicate: bool = False) -> int:
    """Divides two integers. If allow_replicate=True, allows b > a when b % a == 0, returning 1."""
    if allow_replicate and b > a:
        assert b % a == 0, f"{b = } must be divisible by {a = } for KV head replication"
        return 1
    assert a % b == 0, f"{a = } must be divisible by {b = }"
    return a // b


def div_ceil(a: int, b: int) -> int:
    """Divides two integers, rounding up"""
    return (a + b - 1) // b


def align_ceil(a: int, b: int) -> int:
    """Aligns a to the next multiple of b"""
    return div_ceil(a, b) * b


def align_down(a: int, b: int) -> int:
    """Aligns a to the previous multiple of b"""
    return (a // b) * b


def mem_GB(size: int) -> str:
    """Format a byte count as a human-readable GiB string for logs."""
    return f"{size / (1024**3):.2f} GiB"


def trim_working_set(when: str) -> None:
    """Windows: drop this process's working set (EmptyWorkingSet). ``when`` names the load step in the log.

    Loading leaves several GiB of clean, file-backed GGUF pages (the np.memmap views) in the
    working set, and Windows counts them as in use, not available, until it trims them under
    pressure. gpu-guard kills the engine on low *available* RAM first, so trim them now.
    Pinned memory stays put; anything else still needed faults back in from standby.
    Measured 2026-12-11 for the trim after load: available RAM 4.1 -> 8.5 GiB, decode unaffected.
    Since 2026-12-21 also before the expert banks and before the GDN state pool, because on
    2026-12-20 available RAM fell to 0.45 GiB there, before the trim after load could run.
    Best-effort; FREETOKEN_TRIM_AFTER_LOAD=0 turns all of them off.
    """
    import os

    if os.name != "nt" or os.environ.get("FREETOKEN_TRIM_AFTER_LOAD", "1") == "0":
        return
    from .logger import init_logger

    logger = init_logger(__name__)
    try:
        import ctypes

        from freetoken.ram_preflight import ram

        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        before = ram()[1]
        ok = psapi.EmptyWorkingSet(kernel32.GetCurrentProcess())
        logger.info(f"trimmed working set {when}: available RAM {before:.2f} -> {ram()[1]:.2f} GiB (EmptyWorkingSet ok={bool(ok)})")
    except Exception as exc:  # noqa: BLE001 -- a nicety; never block loading or serving
        logger.warning(f"working-set trim {when} failed: {exc}")


class Unset:
    pass


UNSET = Unset()
