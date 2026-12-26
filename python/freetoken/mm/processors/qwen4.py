"""Qwen4 image and video processor: the Qwen VL image path plus video the way the checkpoint's own processing_qwen4.py expands it.

Frame sampling, sizing, normalizing and patching all come from the checkpoint's Qwen3VLVideoProcessor. A video of T frame pairs becomes T items, one per
"<t seconds>" block: the tower attends inside one pair at a time and rope positions restart at each block, so a block is encoded and placed on its own.
"""

from __future__ import annotations

import struct
import threading
from typing import Any, Callable

import torch

from freetoken.message import MMItem
from freetoken.mm import mm_pad_value
from freetoken.mm.config import MultimodalConfig
from freetoken.mm.processor import PromptReplacement, content_hash
from freetoken.mm.video import VideoFile, _FrameCountMismatch

from .qwen_vl import QwenVLMMProcessor

# decoded frames are resized in groups, so a long full-HD clip never sits in memory at its original size
_RESIZE_CHUNK = 16
# processing_qwen4.py's fallback for a clip that states no frame rate
_DEFAULT_FPS = 24.0


def video_timestamps(indices: list[int], fps: float, temporal_patch: int) -> list[float]:
    """Seconds shown for each frame group: the midpoint of its first and last frame, the last frame repeated to fill a short group."""
    indices = list(indices)
    indices += [indices[-1]] * (-len(indices) % temporal_patch)
    return [(indices[i] / fps + indices[i + temporal_patch - 1] / fps) / 2 for i in range(0, len(indices), temporal_patch)]


class Qwen4MMProcessor(QwenVLMMProcessor):
    def __init__(self, hf_config: Any, model_path: str, mm: MultimodalConfig) -> None:
        super().__init__(hf_config, model_path, mm)
        self.video_token_id = getattr(hf_config, "video_token_id", None)
        self.video_placeholder = None if self.video_token_id is None else [self.video_token_id]
        self._video_processor_instance: Any = None
        self._video_processor_lock = threading.Lock()

    def _video_processor(self) -> Any:
        with self._video_processor_lock:
            if self._video_processor_instance is None:
                from freetoken.utils import load_video_processor

                self._video_processor_instance = load_video_processor(self.model_path)
            return self._video_processor_instance

    def process_video(self, raw: bytes) -> list[MMItem]:
        from transformers.video_utils import VideoMetadata

        processor = self._video_processor()
        with VideoFile(raw) as video:
            fps = video.fps or _DEFAULT_FPS
            for attempt in range(2):
                indices = processor.sample_frames(VideoMetadata(total_num_frames=video.frame_count, fps=fps)).tolist()
                try:
                    frames = self._resized_frames(processor, video, indices)
                    break
                except _FrameCountMismatch as exc:
                    if attempt:
                        raise ValueError(f"could not decode the video: {exc}") from exc
                    video.recount()

        out = processor(videos=[frames], do_resize=False, do_sample_frames=False, cap_pixels_per_frame=True, return_tensors="pt")
        t, h, w = (int(v) for v in out["video_grid_thw"][0])
        pixel_values = out["pixel_values_videos"].to(torch.bfloat16)
        items = []
        for step, seconds in zip(pixel_values.split(h * w), video_timestamps(indices, fps, processor.temporal_patch_size), strict=True):
            feature = step.clone()  # its own storage: a view would carry the whole video over the wire
            item_hash = content_hash(feature, struct.pack("<3i", 1, h, w))
            items.append(
                MMItem(
                    modality="video",
                    hash=item_hash,
                    pad_value=mm_pad_value(item_hash, "video"),
                    offsets=[],
                    feature=feature,
                    model_specific_data={"grid_thw": [1, h, w], "seconds": seconds},
                )
            )
        assert len(items) == t
        return items

    @staticmethod
    def _resized_frames(processor: Any, video: VideoFile, indices: list[int]) -> torch.Tensor:
        """[frames, 3, h, w] uint8 at the size Qwen3VLVideoProcessor.resize picks for the whole clip, resized a few frames at a time."""
        from transformers.image_utils import SizeDict
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor, smart_resize

        n = len(indices)
        factor = processor.patch_size * processor.merge_size
        min_pixels, max_pixels = processor.size["shortest_edge"], processor.size["longest_edge"]
        # cap_pixels_per_frame, the qwen-vl-utils behaviour: a short clip gets at most max_video_tokens a frame, not the whole budget
        per_frame = max(min(processor.max_video_tokens * factor**2, max_pixels // n), int(min_pixels * 1.05))
        size: SizeDict | None = None
        out: torch.Tensor | None = None
        chunk: list[torch.Tensor] = []
        done = 0

        def flush() -> None:
            nonlocal done
            batch = torch.stack(chunk).permute(0, 3, 1, 2).contiguous()
            batch = super(Qwen3VLVideoProcessor, processor).resize(image=batch, size=size, resample=processor.resample)
            out[done : done + len(chunk)] = batch
            done += len(chunk)
            chunk.clear()

        for frame in video.frames(indices):
            if size is None:
                height, width = smart_resize(
                    num_frames=n, height=frame.shape[0], width=frame.shape[1], temporal_factor=processor.temporal_patch_size,
                    factor=factor, min_pixels=min_pixels, max_pixels=per_frame * n,
                )  # fmt: skip
                size = SizeDict(height=height, width=width)
                out = torch.empty((n, 3, height, width), dtype=torch.uint8)
                shape = frame.shape
            elif frame.shape != shape:
                raise ValueError("the video changes its frame size partway through")
            chunk.append(torch.from_numpy(frame))
            if len(chunk) == _RESIZE_CHUNK:
                flush()
        if chunk:
            flush()
        assert out is not None and done == n
        return out

    def video_replacement(self, item: MMItem, encode_text: Callable[[str], list[int]]) -> PromptReplacement:
        """One "<t seconds><|vision_start|>pads<|vision_end|>" block; the blocks of a video sit between the vision_start and vision_end the chat template renders."""
        _, h, w = item.grid_thw
        full = encode_text(f"<{item.seconds:.1f} seconds><|vision_start|><|video_pad|><|vision_end|>")
        at = full.index(self.video_token_id)
        full[at : at + 1] = [self.video_token_id] * (h * w // self.merge**2)
        return PromptReplacement.select_token_id(full, self.video_token_id)


__all__ = ["Qwen4MMProcessor", "video_timestamps"]
