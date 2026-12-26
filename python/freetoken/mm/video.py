"""Frame decoding for client-supplied videos: ffprobe / ffmpeg subprocesses over a temp file.

Only decoding lives here. Which frames to take, their size and their timestamps are the family's, from the checkpoint's own video processor.
Raises plain ValueError on bad input, like mm.media.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from fractions import Fraction
from typing import IO, Any, Iterator, Sequence

import numpy as np

# self-contained containers only: playlist and concat formats would let an upload name other files
_FORMATS = "mov,matroska,avi,mpeg,mpegts,flv,ogg,gif,asf"
_MAX_FRAME_PIXELS = 8192 * 4320
_TIMEOUT_S = 300.0
_INPUT = ("-protocol_whitelist", "file", "-format_whitelist", _FORMATS)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class _FrameCountMismatch(Exception):
    pass


class VideoFile:
    """An uploaded video on disk for as long as the context is open; frame_count and fps describe its first real video stream."""

    def __init__(self, raw: bytes) -> None:
        self._raw = raw
        self._dir: tempfile.TemporaryDirectory | None = None
        self.path = ""
        self.frame_count = 0
        self.fps: float | None = None

    def __enter__(self) -> VideoFile:
        self._dir = tempfile.TemporaryDirectory(prefix="freetoken-video-", ignore_cleanup_errors=True)
        try:
            self.path = os.path.join(self._dir.name, "input")
            with open(self.path, "wb") as f:
                f.write(self._raw)
            self._raw = b""
            stream = self._probe("-count_packets", "nb_read_packets,avg_frame_rate,r_frame_rate,width,height")
            if int(stream.get("width") or 0) * int(stream.get("height") or 0) > _MAX_FRAME_PIXELS:
                raise ValueError(f"video frames are {stream['width']}x{stream['height']}; the limit is {_MAX_FRAME_PIXELS} pixels a frame")
            self.frame_count = int(stream.get("nb_read_packets") or 0)
            self.fps = _rate(stream.get("avg_frame_rate")) or _rate(stream.get("r_frame_rate"))
            if self.frame_count < 1:
                raise ValueError("the video has no frames")
        except BaseException:
            self._dir.cleanup()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        assert self._dir is not None
        self._dir.cleanup()

    def _probe(self, count_flag: str, entries: str) -> dict[str, Any]:
        cmd = ["ffprobe", "-v", "error", *_INPUT, "-select_streams", "V:0", count_flag, "-show_entries", f"stream={entries}", "-of", "json", self.path]
        try:
            done = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=_TIMEOUT_S, creationflags=_NO_WINDOW)
        except FileNotFoundError:
            raise ValueError("video input needs ffmpeg and ffprobe on the server's PATH") from None
        except subprocess.TimeoutExpired:
            raise ValueError(f"reading the video took over {_TIMEOUT_S:.0f} seconds") from None
        if done.returncode != 0:
            raise ValueError(f"not a readable video: {self._message(done.stderr)}")
        streams = json.loads(done.stdout or b"{}").get("streams") or []
        if not streams:
            raise ValueError("the file has no video stream")
        return streams[0]

    def _message(self, stderr: bytes) -> str:
        lines = stderr.decode("utf-8", "replace").replace(self.path, "<video>").strip().splitlines()
        return lines[-1] if lines else "unknown ffmpeg error"

    def recount(self) -> int:
        """Count the frames that really decode; packets can outnumber them in a damaged or edited file."""
        self.frame_count = int(self._probe("-count_frames", "nb_read_frames").get("nb_read_frames") or 0)
        if self.frame_count < 1:
            raise ValueError("the video has no decodable frames")
        return self.frame_count

    def frames(self, indices: Sequence[int]) -> Iterator[np.ndarray]:
        """The frames at these ascending, distinct indices as [height, width, 3] uint8 RGB, rotated the way the file says to show them."""
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", *_INPUT, "-i", self.path, "-map", "0:V:0", "-vf", f"select='{_select([int(i) for i in indices])}'",
            "-fps_mode", "passthrough", "-frames:v", str(len(indices)), "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "pipe:1",
        ]  # fmt: skip
        with tempfile.TemporaryFile() as err:
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, creationflags=_NO_WINDOW)
            except FileNotFoundError:
                raise ValueError("video input needs ffmpeg and ffprobe on the server's PATH") from None
            timed_out = threading.Event()

            def expire() -> None:
                timed_out.set()
                proc.kill()

            timer = threading.Timer(_TIMEOUT_S, expire)
            timer.start()
            got = 0
            try:
                assert proc.stdout is not None
                while (frame := _read_ppm(proc.stdout)) is not None:
                    got += 1
                    yield frame
                code = proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
            if timed_out.is_set():
                raise ValueError(f"decoding the video took over {_TIMEOUT_S:.0f} seconds")
            if code != 0:
                err.seek(0)
                raise ValueError(f"could not decode the video: {self._message(err.read())}")
            if got != len(indices):
                raise _FrameCountMismatch(f"asked for {len(indices)} frames, decoded {got}")


def _select(indices: list[int]) -> str:
    """An ffmpeg expression true for these ascending frame numbers, as a binary search: ffmpeg refuses expressions nested over 100 deep, which a plain sum of 100 terms already is."""
    if len(indices) == 1:
        return f"eq(n,{indices[0]})"
    mid = len(indices) // 2
    return f"if(lt(n,{indices[mid]}),{_select(indices[:mid])},{_select(indices[mid:])})"


def _rate(text: str | None) -> float | None:
    try:
        rate = float(Fraction(text or "0"))
    except (ValueError, ZeroDivisionError):
        return None
    return rate if rate > 0 else None


def _read_ppm(stream: IO[bytes]) -> np.ndarray | None:
    """One binary PPM as ffmpeg writes it: magic, "width height" and maxval lines, then the RGB bytes; None at the end or on a cut-off frame."""
    if stream.readline() != b"P6\n":
        return None
    width, height = (int(v) for v in stream.readline().split())
    if stream.readline() != b"255\n":
        return None
    data = bytearray(width * height * 3)
    view = memoryview(data)
    filled = 0
    while filled < len(data):
        n = stream.readinto(view[filled:])  # type: ignore[attr-defined]
        if not n:
            return None
        filled += n
    return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)


__all__ = ["VideoFile"]
