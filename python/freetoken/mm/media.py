"""Client-supplied image and video handling: ref collection, the accept gate, and byte fetching.

Raises plain ValueError on bad input; the server layer maps it to its wire error type.
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from freetoken.server.args import ServerArgs

_MAX_IMAGE_BYTES = 32 << 20
_MAX_VIDEO_BYTES = 256 << 20


def collect_image_refs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pop the image refs out of rendered messages in prompt order; the bare {"type": "image"} parts stay for the chat template."""
    return _collect_refs(messages, "image")


def collect_video_refs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """collect_image_refs for {"type": "video"} parts."""
    return _collect_refs(messages, "video")


def _collect_refs(messages: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == kind:
                ref = part.pop("freetoken_ref", None)
                if ref:
                    refs.append(ref)
    return refs


def image_reject_reason(config: ServerArgs) -> str | None:
    """None when this server can accept image inputs, else the client-facing reason."""
    if "image" in config.served_modalities:
        return None
    if config.mm.text_model_only:
        return "image input is disabled on this server (--text-model-only)"
    if "vision" in config.mm.disabled_encoders:
        return "image input is disabled on this server (--mm-disable)"
    return "the served model has no vision support"


def video_reject_reason(config: ServerArgs) -> str | None:
    """image_reject_reason for video inputs."""
    if "video" in config.served_modalities:
        return None
    if config.mm.text_model_only:
        return "video input is disabled on this server (--text-model-only)"
    if "vision" in config.mm.disabled_encoders:
        return "video input is disabled on this server (--mm-disable)"
    return "the served model has no video support"


def _check_media_domain(url: str, config: ServerArgs) -> None:
    """Reject a URL whose hostname is not in --allowed-media-domains; empty allowlist admits any domain."""
    from urllib.parse import urlparse

    raw = config.allowed_media_domains
    allowed = {d.strip().lower().rstrip(".") for d in raw.split(",") if d.strip()}
    if not allowed:
        return
    host = (urlparse(url).hostname or "").rstrip(".")
    if host not in allowed:
        raise ValueError(
            f"the URL must be from one of the allowed domains: {sorted(allowed)}; "
            f"input URL domain: {host or '<none>'}"
        )


def _load_local_media(url: str, config: ServerArgs, max_bytes: int | None = None) -> bytes:
    """Read a file:// ref; the resolved path must be a strict subpath of --allowed-local-media-path."""
    from pathlib import Path
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    root = config.allowed_local_media_path
    if not root:
        raise ValueError("cannot load local files without --allowed-local-media-path")
    spec = urlparse(url)
    # RFC 8089: empty authority and localhost identify the local machine.
    if spec.netloc and spec.netloc.lower().rstrip(".") != "localhost":
        raise ValueError("file:// URLs must have no host or use localhost")
    filepath = Path(url2pathname(spec.path or ""))
    # resolve() follows symlinks, so a link inside the root escaping it is rejected too
    resolved = filepath.resolve()
    if Path(root).resolve() not in resolved.parents:
        raise ValueError(
            f"the file path {filepath} must be a subpath of "
            f"--allowed-local-media-path {root}"
        )
    if max_bytes is not None and resolved.stat().st_size > max_bytes:
        raise ValueError(f"the file exceeds {max_bytes} bytes")
    return resolved.read_bytes()


async def fetch_image_bytes(refs: list[dict[str, Any]], config: ServerArgs) -> list[bytes]:
    """Resolve collected image refs (URLs / base64) to raw bytes, in order."""
    out: list[bytes] = []
    for ref in refs:
        data = ref.get("data") or ""
        try:
            if ref.get("kind") == "b64":
                out.append(base64.b64decode(data))
            elif data.startswith("data:"):
                out.append(base64.b64decode(data.split(",", 1)[1]))
            elif data.startswith(("http://", "https://")):
                _check_media_domain(data, config)
                import httpx

                # redirect targets are not re-checked against the allowlist
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                    resp = await client.get(data)
                    resp.raise_for_status()
                    if len(resp.content) > _MAX_IMAGE_BYTES:
                        raise ValueError(f"image exceeds {_MAX_IMAGE_BYTES} bytes")
                    out.append(resp.content)
            elif data.startswith("file://"):
                out.append(_load_local_media(data, config))
            else:
                raise ValueError(
                    "unsupported image source (expect http(s)/file url or base64)"
                )
        except Exception as exc:  # noqa: BLE001 -- input-driven, client-classifiable
            raise ValueError(f"could not load image: {exc}") from exc
    return out


async def fetch_video_bytes(refs: list[dict[str, Any]], config: ServerArgs) -> list[bytes]:
    """fetch_image_bytes for videos: the same sources and gates, with one size limit on every source, checked before a file or URL is read whole."""
    out: list[bytes] = []
    for ref in refs:
        data = ref.get("data") or ""
        try:
            if ref.get("kind") == "b64" or data.startswith("data:"):
                encoded = data.split(",", 1)[1] if data.startswith("data:") else data
                if len(encoded) // 4 * 3 > _MAX_VIDEO_BYTES + 3:
                    raise ValueError(f"video exceeds {_MAX_VIDEO_BYTES} bytes")
                out.append(base64.b64decode(encoded))
            elif data.startswith(("http://", "https://")):
                _check_media_domain(data, config)
                import httpx

                # redirect targets are not re-checked against the allowlist
                async with (
                    httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client,
                    client.stream("GET", data) as resp,
                ):
                    resp.raise_for_status()
                    body = bytearray()
                    async for chunk in resp.aiter_bytes():
                        body += chunk
                        if len(body) > _MAX_VIDEO_BYTES:
                            raise ValueError(f"video exceeds {_MAX_VIDEO_BYTES} bytes")
                    out.append(bytes(body))
            elif data.startswith("file://"):
                out.append(_load_local_media(data, config, _MAX_VIDEO_BYTES))
            else:
                raise ValueError("unsupported video source (expect http(s)/file url or base64)")
        except Exception as exc:  # noqa: BLE001 -- input-driven, client-classifiable
            raise ValueError(f"could not load video: {exc}") from exc
    return out


__all__ = [
    "collect_image_refs",
    "collect_video_refs",
    "fetch_image_bytes",
    "fetch_video_bytes",
    "image_reject_reason",
    "video_reject_reason",
]
