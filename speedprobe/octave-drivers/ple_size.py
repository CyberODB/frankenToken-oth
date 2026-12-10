"""Size of the GGUF PLE table (measurement, 2026-12-06)."""
import sys

sys.path.insert(0, "E:/freetoken-024-octave/python")
from freetoken.models.qwen4_exp.ple_disk import resolve_row_source

src = resolve_row_source(sys.argv[1])
total = src.total_rows * src.row_bytes
print(f"rows {src.total_rows} row_bytes {src.row_bytes} ggml_type {src.ggml_type} values {src.row_values}")
print(f"table {total} B = {total / 2**30:.2f} GiB; files {src.paths} base {src.extent_base}")
