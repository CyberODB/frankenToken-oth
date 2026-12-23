"""Positional file reads shared by the threaded bank readers: O_DIRECT + ``preadv`` where the OS has them, plain unbuffered reads where it doesn't (Windows)."""

from __future__ import annotations

import ctypes
import os
import threading
import time

from .logger import init_logger

logger = init_logger(__name__)

_HAS_DIRECT = hasattr(os, "O_DIRECT") and hasattr(os, "preadv")


def drop_file_cache(path: str, offset: int = 0, nbytes: int = 0) -> None:
    """Drop ``path[offset : offset + nbytes]`` from the page cache (``nbytes=0``: to the end). Best effort; Windows has no such call."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def read_exact(files: dict, path: str, offset: int, addr: int, nbytes: int, waits: tuple[float, ...] = (0.1, 1.0)) -> None:
    """Fill ``nbytes`` of memory at ``addr`` from ``path[offset:]``. ``files`` is the calling thread's own path -> handle cache.

    A failed read is retried on a fresh handle, once per entry in ``waits`` (seconds): expert reads happen inside the scheduler loop, where one passing disk error would end the engine for every chat.
    """
    dst = memoryview((ctypes.c_char * nbytes).from_address(addr)).cast("B")
    for wait in (*waits, None):
        try:
            f = files.get(path)
            if f is None:
                f = files[path] = open(path, "rb", buffering=0)
            f.seek(offset)
            got = 0
            while got < nbytes:
                n = f.readinto(dst[got:])
                if not n:
                    raise OSError(f"{path}: short read at {offset + got} ({got} of {nbytes} bytes)")
                got += n
            return
        except OSError as e:
            if (f := files.pop(path, None)) is not None:
                f.close()
            if wait is None:
                raise
            logger.warning(f"file read failed, retrying in {wait:g} s: {path} at {offset}: {e}")
            time.sleep(wait)


class DirectReader:
    """One file, read at any offset from many threads at once.

    With O_DIRECT all threads share one fd, and callers keep offsets and buffers block-aligned. Without it each thread gets its own handle, because ``seek`` + ``readinto`` on a shared one would race; ``readinto`` releases the GIL, so the reads still overlap.
    """

    def __init__(self, path: str):
        self._path = path
        self._fd = os.open(path, os.O_RDONLY | os.O_DIRECT) if _HAS_DIRECT else None
        self._local = threading.local()
        self._files: list = []
        self._lock = threading.Lock()

    def read_into(self, dst: memoryview, offset: int) -> int:
        """One read into ``dst`` from ``offset``; returns the byte count, which can be short (always is at the end of the file)."""
        if self._fd is not None:
            return os.preadv(self._fd, [dst], offset)
        f = getattr(self._local, "file", None)
        if f is None:
            f = self._local.file = open(self._path, "rb", buffering=0)
            with self._lock:
                self._files.append(f)
        f.seek(offset)
        return f.readinto(dst)

    def __enter__(self) -> "DirectReader":
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        for f in self._files:
            f.close()
        self._files.clear()


__all__ = ["DirectReader", "drop_file_cache", "read_exact"]
