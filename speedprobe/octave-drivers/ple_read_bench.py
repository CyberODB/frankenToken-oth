"""Random PLE row reads through the engine's own RowStore, by reader thread count (measurement, 2026-12-10).

Usage: python -I ple_read_bench.py <gguf part 1> [rows] [threads,...]
Reads `rows` random distinct rows of the GGUF PLE table (O_DIRECT / NO_BUFFERING, as the engine does),
once per thread count; prints seconds, rows/s and us per row. Read-only on the model file."""
import os
import sys
import time

sys.path.insert(0, "E:/freetoken-024-octave/python")
import torch

from freetoken.models.qwen4_exp.ple_disk import resolve_row_source

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 65536
threads = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "16,32,64").split(",")]
src = resolve_row_source(path)
if os.getenv("RS_PYD"):  # bench a scratch build instead of the tree's .pyd
    import importlib.util

    spec = importlib.util.spec_from_file_location("freetoken.kernel._row_store", os.environ["RS_PYD"])
    _row_store = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_row_store)
else:
    from freetoken.kernel import _row_store

g = torch.Generator().manual_seed(int(os.getenv("SEED", "1234")))  # new SEED = rows not in any cache
for i, t in enumerate(threads):
    os.environ["FREETOKEN_ROW_STORE_READER_THREADS"] = str(t)
    store = _row_store.RowStore(list(src.paths), list(src.extent_file), list(src.extent_base),
                                src.rows_per_extent, src.row_bytes, src.row_stride, True)
    rows = torch.randint(0, src.total_rows, (n,), generator=g, dtype=torch.int64)  # fresh rows: no cache reuse
    buf = torch.empty(n * src.row_bytes, dtype=torch.uint8)
    t0 = time.perf_counter()
    store.stage_rows(rows.data_ptr(), n, buf.data_ptr())
    store.flush()
    dt = time.perf_counter() - t0
    print(f"[{i + 1}/{len(threads)}] {store.io_backend()}: {n} rows {dt:.2f}s = {n / dt:,.0f} rows/s, {dt / n * 1e6:.1f} us/row", flush=True)
    del store
