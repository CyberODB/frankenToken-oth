"""Run win_direct_iops.py after importing what ple_read_bench.py imports: do the imports alone slow disk reads? (measurement, 2026-12-10)

Usage: python -I ctypes_after_import.py <gguf part 1> <gguf part 2> [reads] [threads] [stage]
stage: 0 = imports only, 1 = + build a RowStore, 2 = + one RowStore flush first."""
import os
import runpy
import sys

sys.path.insert(0, "E:/freetoken-024-octave/python")
import torch

from freetoken.models.qwen4_exp.ple_disk import resolve_row_source

part1, part2 = sys.argv[1], sys.argv[2]
n, t = sys.argv[3] if len(sys.argv) > 3 else "16000", sys.argv[4] if len(sys.argv) > 4 else "16"
stage = int(sys.argv[5]) if len(sys.argv) > 5 else 0
src = resolve_row_source(part1)
from freetoken.kernel import _row_store

keep = None
if stage >= 1:
    keep = _row_store.RowStore(list(src.paths), list(src.extent_file), list(src.extent_base),
                               src.rows_per_extent, src.row_bytes, src.row_stride, True)
    print("built", keep.io_backend(), flush=True)
if stage >= 2:
    rows = torch.randint(0, src.total_rows, (2000,), dtype=torch.int64)
    buf = torch.empty(2000 * src.row_bytes, dtype=torch.uint8)
    keep.stage_rows(rows.data_ptr(), 2000, buf.data_ptr())
    keep.flush()
    print("flushed 2000 rows", flush=True)
sys.argv = ["win_direct_iops.py", part2, n, t]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "win_direct_iops.py"), run_name="__main__")
