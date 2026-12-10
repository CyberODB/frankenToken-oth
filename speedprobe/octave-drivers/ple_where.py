"""Which file and offsets the PLE row source points at (measurement, 2026-12-10).

Usage: python -I ple_where.py <gguf part 1>"""
import sys

sys.path.insert(0, "E:/freetoken-024-octave/python")
from freetoken.models.qwen4_exp.ple_disk import resolve_row_source

src = resolve_row_source(sys.argv[1])
print("paths", list(src.paths))
print("extent_file", list(src.extent_file)[:8], "n extents", len(src.extent_file))
print("extent_base", list(src.extent_base)[:8])
print("rows_per_extent", src.rows_per_extent, "row_bytes", src.row_bytes, "row_stride", src.row_stride, "total", src.total_rows)
