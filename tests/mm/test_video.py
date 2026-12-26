"""Video input on CPU with small synthetic clips: decoding, and Qwen4's items, token ids and positions against transformers' own processor code."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from freetoken.mm import MM_PAD_SHIFT_VALUE, MM_VIDEO_PAD_SHIFT_VALUE, mm_pad_value, restore_placeholder
from freetoken.mm import video as video_module
from freetoken.mm.config import MultimodalConfig
from freetoken.mm.processors.qwen4 import Qwen4MMProcessor, video_timestamps
from freetoken.mm.video import VideoFile, _FrameCountMismatch, _select

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg and ffprobe not on PATH")

IMAGE, VIDEO, VS, VE = 1001, 1002, 1003, 1004
SPECIALS = {"<|image_pad|>": IMAGE, "<|video_pad|>": VIDEO, "<|vision_start|>": VS, "<|vision_end|>": VE}
SIZE = {"shortest_edge": 4096, "longest_edge": 25165824}


def _encode(text):
    """One id per character, control tokens recognized."""
    return [SPECIALS[p] if p in SPECIALS else ord(p) for p in re.findall(r"<\|\w+\|>|.", text, re.S)]


def _ffmpeg(*args, data=None):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], input=data, capture_output=True, check=True).stdout


def _clip(path, n, width=64, height=48, fps=4, level=lambda i: i % 256):
    """A lossless clip whose frame i is the flat colour (level(i), i // 256, 77)."""
    frames = np.empty((n, height, width, 3), dtype=np.uint8)
    for i in range(n):
        frames[i] = (level(i), i // 256, 77)
    _ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", fps, "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", path, data=frames.tobytes())
    return path.read_bytes()


def _number(frame):
    return int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1])


def _video_processor():
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    return Qwen3VLVideoProcessor.from_dict(
        {"size": dict(SIZE), "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    )


@pytest.fixture
def proc():
    from transformers import Qwen2VLImageProcessor

    hf = SimpleNamespace(
        image_token_id=IMAGE, video_token_id=VIDEO,
        vision_config=SimpleNamespace(spatial_merge_size=2, patch_size=16, in_channels=3, temporal_patch_size=2),
        text_config=SimpleNamespace(rope_parameters={"mrope_section": [11, 11, 10]}),
    )  # fmt: skip
    p = Qwen4MMProcessor(hf, "/fake", MultimodalConfig())
    p._video_processor_instance = _video_processor()
    image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 4096, "longest_edge": 262144})
    p._image_processor = lambda: image_processor
    return p


def _apply(proc, text, images=None, videos=None):
    return proc.apply(torch.tensor(_encode(text), dtype=torch.int32), images, videos, _encode)


def _png():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (96, 64), (10, 200, 30)).save(buf, format="PNG")
    return buf.getvalue()


# ---- decoding


@needs_ffmpeg
@pytest.mark.parametrize("count", [1, 2, 101, 768])
def test_frames_come_back_by_number(tmp_path, count):
    raw = _clip(tmp_path / "clip.mkv", 1000, width=16, height=16)
    indices = np.linspace(0, 999, count).round().astype(int).tolist()
    with VideoFile(raw) as video:
        assert (video.frame_count, video.fps) == (1000, 4.0)
        assert [_number(f) for f in video.frames(indices)] == indices


def test_select_nests_far_below_ffmpegs_limit():
    text = _select(list(range(0, 7680, 10)))
    depth = deepest = 0
    for c in text:
        depth += (c == "(") - (c == ")")
        deepest = max(deepest, depth)
    assert depth == 0 and deepest < 20


@needs_ffmpeg
def test_rotation_metadata_is_applied(tmp_path):
    flat = tmp_path / "flat.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x32:r=4:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", flat)
    turned = tmp_path / "turned.mp4"
    _ffmpeg("-display_rotation", 90, "-i", flat, "-c", "copy", turned)
    with VideoFile(flat.read_bytes()) as a, VideoFile(turned.read_bytes()) as b:
        (fa,), (fb,) = list(a.frames([1])), list(b.frames([1]))
    assert fa.shape == (32, 64, 3) and fb.shape == (64, 32, 3)
    # the angle is counterclockwise
    assert np.abs(np.rot90(fa).astype(int) - fb.astype(int)).mean() < 3


@needs_ffmpeg
def test_unreadable_uploads_are_value_errors(tmp_path):
    with pytest.raises(ValueError, match="not a readable video"), VideoFile(b"not a video"):
        pass
    _ffmpeg("-f", "lavfi", "-i", "sine=d=0.2", tmp_path / "sound.mp4")
    with pytest.raises(ValueError, match="no video stream"), VideoFile((tmp_path / "sound.mp4").read_bytes()):
        pass
    # a playlist could point ffmpeg at other files on the server
    _clip(tmp_path / "secret.mkv", 4)
    playlist = f"ffconcat version 1.0\nfile '{(tmp_path / 'secret.mkv').as_posix()}'\n".encode()
    with pytest.raises(ValueError, match="not a readable video"), VideoFile(playlist):
        pass


@needs_ffmpeg
def test_oversized_frames_are_refused(tmp_path, monkeypatch):
    raw = _clip(tmp_path / "clip.mkv", 2)
    monkeypatch.setattr(video_module, "_MAX_FRAME_PIXELS", 64 * 48 - 1)
    with pytest.raises(ValueError, match="64x48"), VideoFile(raw):
        pass


@needs_ffmpeg
def test_a_wrong_frame_count_is_recounted_once(tmp_path, proc, monkeypatch):
    raw = _clip(tmp_path / "clip.mkv", 8)
    want = proc.process_video(raw)
    enter = VideoFile.__enter__

    def overcount(self):
        enter(self)
        self.frame_count = 12
        return self

    monkeypatch.setattr(VideoFile, "__enter__", overcount)
    got = proc.process_video(raw)
    assert [i.hash for i in got] == [i.hash for i in want]
    monkeypatch.setattr(VideoFile, "recount", lambda self: self.frame_count)
    with pytest.raises(ValueError, match="could not decode the video") as failed:
        proc.process_video(raw)
    assert isinstance(failed.value.__cause__, _FrameCountMismatch)


# ---- Qwen4


def test_timestamps_are_pair_midpoints_and_repeat_the_last_frame():
    assert video_timestamps([0, 12, 24, 36], 24.0, 2) == [0.25, 1.25]
    assert video_timestamps([0, 12, 24], 24.0, 2) == [0.25, 1.0]


@needs_ffmpeg
@pytest.mark.parametrize("n, sampled", [(12, 6), (13, 6), (14, 7), (70, 35)])
def test_items_hold_the_official_pixels(tmp_path, proc, n, sampled):
    """One item per frame pair, together bit-equal to one Qwen3VLVideoProcessor call on the whole clip; 7 and 35 frames end on a repeated one."""
    raw = _clip(tmp_path / "clip.mkv", n, width=200, height=120, level=lambda i: 3 * i)
    items = proc.process_video(raw)
    indices = np.linspace(0, n - 1, sampled).round().astype(int).tolist()
    with VideoFile(raw) as video:
        every = torch.from_numpy(np.stack(list(video.frames(range(n))))).permute(0, 3, 1, 2)
    from transformers.video_utils import VideoMetadata

    vp = _video_processor()
    assert vp.sample_frames(VideoMetadata(total_num_frames=n, fps=4.0)).tolist() == indices
    out = vp(videos=[every[indices]], do_sample_frames=False, cap_pixels_per_frame=True, return_tensors="pt")
    t, h, w = out["video_grid_thw"][0].tolist()
    assert len(items) == t == (sampled + 1) // 2
    assert all(i.modality == "video" and i.grid_thw == [1, h, w] for i in items)
    assert torch.equal(torch.cat([i.feature for i in items]), out["pixel_values_videos"].to(torch.bfloat16))
    assert [i.seconds for i in items] == video_timestamps(indices, 4.0, 2)
    # each item owns its storage, so the wire carries one pair and not the clip
    assert all(i.feature.untyped_storage().nbytes() == i.feature.numel() * 2 for i in items)


def _official_ids(text, grids):
    """processing_qwen4.py's expansion: each video_pad becomes every "<t seconds>" block of its video as one string."""
    for blocks in grids:
        text = text.replace("<|video_pad|>", "".join(f"<{s:.1f} seconds><|vision_start|>" + "<|VIDEO|>" * n + "<|vision_end|>" for s, n in blocks), 1)
    return _encode(text.replace("<|VIDEO|>", "<|video_pad|>"))


def _official_positions(ids, image_grids, video_grids):
    M = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    owner = next(c for c in vars(M).values() if isinstance(c, type) and "get_rope_index" in vars(c))
    holder = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    holder.get_vision_position_ids = MethodType(owner.get_vision_position_ids, holder)
    ids = torch.tensor([ids])
    kinds = (ids == IMAGE).int() + (ids == VIDEO).int() * 2
    pos, delta = owner.get_rope_index(
        holder, ids, kinds, image_grid_thw=torch.tensor(image_grids) if image_grids else None, video_grid_thw=torch.tensor(video_grids)
    )
    return pos[:, 0].long(), int(delta)


@needs_ffmpeg
def test_images_and_videos_mix_in_prompt_order(tmp_path, proc):
    a = _clip(tmp_path / "a.mkv", 12, width=200, height=120)
    b = _clip(tmp_path / "b.mkv", 6, width=96, height=160, level=lambda i: 200 - i)
    text = (
        "one<|vision_start|><|video_pad|><|vision_end|>two<|vision_start|><|image_pad|><|vision_end|>"
        "three<|vision_start|><|video_pad|><|vision_end|>?"
    )
    r = _apply(proc, text, [_png()], [a, b])
    items_a, items_b = proc.process_video(a), proc.process_video(b)
    (image,) = [i for i in r.mm_items if i.modality == "image"]
    assert [i.hash for i in r.mm_items] == [i.hash for i in (*items_a, image, *items_b)]
    starts = [i.offsets[0][0] for i in r.mm_items]
    assert starts == sorted(starts)
    for item in r.mm_items:
        ((lo, hi),) = item.offsets
        assert set(r.input_ids[lo:hi].tolist()) == {item.pad_value} and item.pad_value == mm_pad_value(item.hash, item.modality)

    _, ih, iw = image.grid_thw
    blocks = [[(i.seconds, i.grid_thw[1] * i.grid_thw[2] // 4) for i in v] for v in (items_a, items_b)]
    want = _official_ids(text.replace("<|image_pad|>", "<|image_pad|>" * (ih * iw // 4)), blocks)
    assert restore_placeholder(r.input_ids, IMAGE, VIDEO).tolist() == want
    pos, delta = _official_positions(want, [image.grid_thw], [[len(v), *v[0].grid_thw[1:]] for v in (items_a, items_b)])
    assert torch.equal(r.mrope_positions.long(), pos) and r.mrope_delta == delta


@needs_ffmpeg
def test_a_still_video_shares_one_hash_between_its_blocks(tmp_path, proc):
    raw = _clip(tmp_path / "still.mkv", 16, level=lambda i: 90)
    r = _apply(proc, "<|video_pad|>", videos=[raw])
    assert len(r.mm_items) == 4 and len({i.hash for i in r.mm_items}) == 1
    # the timestamps between them still tell the blocks apart in the prompt
    assert len({tuple(r.input_ids[i.offsets[0][0] - 14 : i.offsets[0][0]].tolist()) for i in r.mm_items}) == 4


def test_placeholder_and_video_counts_must_agree(proc):
    with pytest.raises(ValueError, match="2 video placeholders .* 1 videos"):
        _apply(proc, "<|video_pad|>a<|video_pad|>", videos=[b""])
    with pytest.raises(ValueError, match="1 video placeholders .* 0 videos"):
        _apply(proc, "<|video_pad|>")


def test_a_family_without_a_video_token_refuses_videos(proc):
    proc.video_placeholder = None
    with pytest.raises(ValueError, match="not supported"):
        _apply(proc, "a", videos=[b""])


# ---- pad ids


def test_pad_ids_tell_images_from_videos():
    for h in (0, 1, (1 << 64) - 1, 0x9E3779B97F4A7C15):
        assert MM_PAD_SHIFT_VALUE <= mm_pad_value(h) < MM_VIDEO_PAD_SHIFT_VALUE <= mm_pad_value(h, "video") < 1 << 31
    ids = torch.tensor([5, mm_pad_value(3), mm_pad_value(3, "video"), 6], dtype=torch.int32)
    assert restore_placeholder(ids, IMAGE, VIDEO).tolist() == [5, IMAGE, VIDEO, 6]


def test_the_official_tower_gives_a_whole_clip_and_its_pairs_the_same_rows():
    """Why one item per frame pair is the same computation: the tower never attends across pairs."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    torch.manual_seed(0)
    config = Qwen3VLVisionConfig(depth=3, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=24, num_position_embeddings=64, deepstack_visual_indexes=[1])
    config._attn_implementation = "eager"
    tower = Qwen3VLVisionModel(config).eval()
    pixels = torch.randn(3 * 4 * 6, 3 * 2 * 16 * 16)
    with torch.no_grad():
        whole = tower(pixels, grid_thw=torch.tensor([[3, 4, 6]]))
        parts = [tower(p, grid_thw=torch.tensor([[1, 4, 6]])) for p in pixels.split(24)]
    assert whole.pooler_output.shape == (18, 24)
    torch.testing.assert_close(whole.pooler_output, torch.cat([p.pooler_output for p in parts]), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(whole.deepstack_features[0], torch.cat([p.deepstack_features[0] for p in parts]), rtol=1e-4, atol=1e-5)
    # the check can fail: a changed pair changes its own rows
    pixels[:24] += 1.0
    with torch.no_grad():
        assert not torch.allclose(tower(pixels[:24], grid_thw=torch.tensor([[1, 4, 6]])).pooler_output, parts[0].pooler_output, atol=1e-3)
