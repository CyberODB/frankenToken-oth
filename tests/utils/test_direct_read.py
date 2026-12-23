import ctypes

import pytest

from freetoken.utils import direct_read

DATA = bytes(range(256)) * 16


class _Broken:
    """A handle whose reads fail, as after a dropped drive or a passing I/O error."""

    closed = False

    def seek(self, offset):
        pass

    def readinto(self, dst):
        raise OSError(1450, "Insufficient system resources")

    def close(self):
        self.closed = True


def _file(tmp_path):
    path = tmp_path / "bank.bin"
    path.write_bytes(DATA)
    return str(path)


def test_failed_read_is_retried_on_a_fresh_handle(tmp_path):
    path, broken, buf = _file(tmp_path), _Broken(), ctypes.create_string_buffer(1000)
    files = {path: broken}
    direct_read.read_exact(files, path, 100, ctypes.addressof(buf), 1000, waits=(0,))
    assert buf.raw == DATA[100:1100]
    assert broken.closed and files[path] is not broken
    files[path].close()


def test_lasting_failure_is_raised_after_the_last_retry(tmp_path, monkeypatch):
    path, buf, sleeps = _file(tmp_path), ctypes.create_string_buffer(1000), []
    monkeypatch.setattr(direct_read.time, "sleep", sleeps.append)
    with pytest.raises(OSError, match="short read"):
        direct_read.read_exact({}, path, len(DATA) - 10, ctypes.addressof(buf), 1000, waits=(1, 2))
    assert sleeps == [1, 2]
