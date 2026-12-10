"""Rows from _row_store.RowStore == bytes read with plain Python file reads (check, 2026-12-10).

Usage: python -I ple_read_verify.py <gguf part 1> [rows]   (RS_PYD=<path> to check a scratch build)
Random rows incl. duplicates, the first and last row; read-only."""
import os
import sys

sys.path.insert(0, "E:/freetoken-024-octave/python")
import torch

from freetoken.models.qwen4_exp.ple_disk import resolve_row_source

if os.getenv("RS_PYD"):
    import importlib.util

    spec = importlib.util.spec_from_file_location("freetoken.kernel._row_store", os.environ["RS_PYD"])
    _row_store = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_row_store)
else:
    from freetoken.kernel import _row_store

src = resolve_row_source(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
store = _row_store.RowStore(list(src.paths), list(src.extent_file), list(src.extent_base),
                            src.rows_per_extent, src.row_bytes, src.row_stride, True)
rows = torch.randint(0, src.total_rows, (n,), dtype=torch.int64)
rows[:50] = rows[50:100]  # duplicates fan out from one read
rows[100], rows[101] = 0, src.total_rows - 1
buf = torch.empty(n * src.row_bytes, dtype=torch.uint8)
store.stage_rows(rows.data_ptr(), n, buf.data_ptr())
store.flush()
got = buf.numpy().reshape(n, src.row_bytes)
bad = 0
with open(src.paths[0], "rb") as f:
    for i, r in enumerate(rows.tolist()):
        e = r // src.rows_per_extent
        f.seek(src.extent_base[e] + (r % src.rows_per_extent) * src.row_stride)
        if f.read(src.row_bytes) != got[i].tobytes():
            bad += 1
print(f"{store.io_backend()}: {n} rows checked, {bad} mismatches -> {'OK' if bad == 0 else 'FAIL'}")
