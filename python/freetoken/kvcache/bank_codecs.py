"""GDN host-bank codecs for testing (ROCm fork, 2026-12-18, claude-code/claude-opus-5-5).

NumPy only; third-party codec libraries are imported on first use, so the engine never needs them unless a
test names one. Used two ways:
  * offline by T:\\robot\\tools\\gdn-bench\\analyze_dumps.py (size, error, timing on real dumped states);
  * in the engine through FREETOKEN_BANK_SIM_FILE "codec=<spec>": the saved copy is encoded and decoded
    once at archive time, so a resume sees exactly the codec's error (the bank itself stays fp32).

A state is a float32 array (..., K, V): K x V per value head. A codec spec is "name" or "name:param".
roundtrip(spec, x) -> (y float32 same shape, stored bytes). lossless(spec, x) -> stored bytes (exactness
checked). Byte counts include scales/headers, so ratio = bytes / x.nbytes is comparable across codecs.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- helpers

def _bitround(x: np.ndarray, keep: int) -> np.ndarray:
    """Round float32 to `keep` mantissa bits (round to nearest even), as numcodecs BitRound / bf16 (keep=7)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    drop = 23 - keep
    if drop <= 0:
        return x.astype(np.float32, copy=True)
    half = np.uint32((1 << (drop - 1)) - 1)
    lsb = (u >> np.uint32(drop)) & np.uint32(1)
    u = (u + half + lsb) & np.uint32((0xFFFFFFFF << drop) & 0xFFFFFFFF)
    return u.view(np.float32)


def _row_scale(x: np.ndarray, qmax: float, group: int | None = None):
    """Per-row (last dim) or per-group absmax scale. Returns (x grouped, scale)."""
    if group:
        xs = x.reshape(*x.shape[:-1], x.shape[-1] // group, group)
    else:
        xs = x[..., None, :]
    s = np.abs(xs).max(axis=-1, keepdims=True) / qmax
    s = np.where(s == 0, 1.0, s).astype(np.float32)
    return xs, s


def _int_quant(x: np.ndarray, bits: int, group: int | None):
    qmax = 2 ** (bits - 1) - 1
    xs, s = _row_scale(x, qmax, group)
    q = np.clip(np.rint(xs / s), -qmax, qmax)
    y = (q * s).reshape(x.shape).astype(np.float32)
    nbytes = (q.size * bits + 7) // 8 + s.size * 4
    return y, nbytes


def _fp8(x: np.ndarray, exp_bits: int, man_bits: int):
    """Emulated fp8 with a per-row scale to the format's max (e4m3: 448, e5m2: 57344). Mantissa rounded,
    exponent range clamped, values below the smallest subnormal step snap to that grid."""
    fmax = {(4, 3): 448.0, (5, 2): 57344.0}[(exp_bits, man_bits)]
    bias = 2 ** (exp_bits - 1) - 1
    sub_step = 2.0 ** (1 - bias - man_bits)
    xs, s = _row_scale(x, fmax)
    v = xs / s
    r = _bitround(v.astype(np.float32), man_bits)
    tiny = np.abs(v) < 2.0 ** (1 - bias)          # subnormal range: fixed step
    r = np.where(tiny, np.rint(v / sub_step) * sub_step, r)
    r = np.clip(r, -fmax, fmax)
    y = (r * s).reshape(x.shape).astype(np.float32)
    return y, r.size + s.size * 4


def _lowrank(x: np.ndarray, rank: int, factor_dtype=np.float32):
    u, sv, vh = np.linalg.svd(x.astype(np.float32), full_matrices=False)
    a = (u[..., :rank] * sv[..., None, :rank]).astype(factor_dtype)
    b = vh[..., :rank, :].astype(factor_dtype)
    y = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float32)
    return y, a.nbytes + b.nbytes


def _blosc(b: bytes, typesize: int, filt: str, codec: str, clevel: int = 5) -> bytes:
    import blosc2
    return blosc2.compress(b, typesize=typesize, clevel=clevel,
                           filter=getattr(blosc2.Filter, filt), codec=getattr(blosc2.Codec, codec))


# --------------------------------------------------------------------------- lossy

def roundtrip(spec: str, x: np.ndarray):
    name, _, p = spec.partition(":")
    x = np.ascontiguousarray(x, dtype=np.float32)
    if name == "fp32":
        return x.copy(), x.nbytes
    if name == "bf16":
        return _bitround(x, 7), x.size * 2
    if name == "fp16":
        return x.astype(np.float16).astype(np.float32), x.size * 2
    if name == "bitround":                       # k mantissa bits, then blosc shuffle+zstd (lossless) on top
        y = _bitround(x, int(p))
        return y, len(_blosc(y.tobytes(), 4, "SHUFFLE", "ZSTD"))
    if name == "fp8e4m3":
        return _fp8(x, 4, 3)
    if name == "fp8e5m2":
        return _fp8(x, 5, 2)
    if name == "int8":                           # per row (what FREETOKEN_BANK_DTYPE=int8 does)
        return _int_quant(x, 8, None)
    if name == "int8g":
        return _int_quant(x, 8, int(p or 32))
    if name == "int4g":
        return _int_quant(x, 4, int(p or 32))
    if name == "lowrank":
        return _lowrank(x, int(p))
    if name == "lowrank16":                      # fp16-stored factors
        return _lowrank(x, int(p), np.float16)
    if name in ("zfp-acc", "zfp-rate", "zfp-prec"):
        import zfpy
        flat = x.reshape(-1, x.shape[-2], x.shape[-1])
        kw = ({"tolerance": float(p)} if name == "zfp-acc" else
              {"rate": float(p)} if name == "zfp-rate" else {"precision": int(p)})
        c = zfpy.compress_numpy(flat, **kw)
        return zfpy.decompress_numpy(c).reshape(x.shape).astype(np.float32), len(c)
    if name in ("sz3-abs", "sz3-rel"):
        import pysz
        flat = x.reshape(-1, x.shape[-1])
        cfg = pysz.szConfig()
        cfg.setDims(*flat.shape)
        mode = pysz.szErrorBoundMode
        if name == "sz3-abs":
            cfg.errorBoundMode = getattr(mode, "ABS")
            cfg.absErrorBound = float(p)
        else:
            cfg.errorBoundMode = getattr(mode, "REL")
            cfg.relErrorBound = float(p)
        c, _ratio = pysz.sz.compress(flat, cfg)
        y, _ = pysz.sz.decompress(c, np.float32, flat.shape)
        return np.asarray(y, dtype=np.float32).reshape(x.shape), int(c.nbytes)
    if name == "fpzip":                          # p = bits of precision kept (0 = lossless)
        import fpzip
        flat = x.reshape(-1, x.shape[-2], x.shape[-1])
        c = fpzip.compress(flat, precision=int(p or 0), order="C")
        return np.asarray(fpzip.decompress(c, order="C"), dtype=np.float32).reshape(x.shape), len(c)
    raise ValueError(f"unknown bank codec {spec!r}")


# --------------------------------------------------------------------------- lossless (offline only)

LOSSLESS = ["zlib", "zstd:3", "zstd:9", "lz4", "blosc-shuffle-lz4", "blosc-shuffle-zstd", "blosc-bitshuffle-zstd",
            "blosc-bytedelta-zstd", "pcodec", "fpzip:0", "zfp-reversible"]


def lossless(spec: str, x: np.ndarray) -> int:
    name, _, p = spec.partition(":")
    x = np.ascontiguousarray(x, dtype=np.float32)
    b = x.tobytes()
    if name == "zlib":
        import zlib
        c = zlib.compress(b, 1); ok = zlib.decompress(c) == b
    elif name == "zstd":
        import zstandard
        c = zstandard.ZstdCompressor(level=int(p or 3)).compress(b)
        ok = zstandard.ZstdDecompressor().decompress(c) == b
    elif name == "lz4":
        import lz4.frame
        c = lz4.frame.compress(b); ok = lz4.frame.decompress(c) == b
    elif name.startswith("blosc-"):
        import blosc2
        _, filt, codec = name.split("-")
        c = _blosc(b, 4, filt.upper(), codec.upper())
        ok = blosc2.decompress(c) == b
    elif name == "pcodec":
        from pcodec import ChunkConfig, standalone
        c = standalone.simple_compress(x.reshape(-1), ChunkConfig())
        ok = np.array_equal(standalone.simple_decompress(c), x.reshape(-1))
    elif name == "fpzip":
        import fpzip
        flat = x.reshape(-1, x.shape[-2], x.shape[-1])
        c = fpzip.compress(flat, precision=0, order="C")
        ok = np.array_equal(np.asarray(fpzip.decompress(c, order="C")).reshape(x.shape), x)
    elif name == "zfp-reversible":
        import zfpy
        flat = x.reshape(-1, x.shape[-2], x.shape[-1])
        c = zfpy.compress_numpy(flat)              # no mode = reversible (lossless)
        ok = np.array_equal(zfpy.decompress_numpy(c).reshape(x.shape), x)
    else:
        raise ValueError(f"unknown lossless codec {spec!r}")
    if not ok:
        raise RuntimeError(f"{spec} did not round-trip exactly")
    return len(c)
