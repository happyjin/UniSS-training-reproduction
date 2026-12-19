"""Resolve a manifest's ``wds://`` audio URI to a waveform.

A manifest line's ``audios[0]`` is a logical URI, not a path:

    wds://unist/audio/processed/shards/dataset=unist/
         process_version=unist_bicodec_qwen3_v2/rank03/train-00001-00000.tar
         ?offset=512&length=12720&format=flac

Everything after ``process_version=`` is the path relative to the local audio
root, and the byte range it names is a complete FLAC file -- not a fragment
needing the surrounding tar, which is why no tar reader appears here.

The tars are large (up to 4 GB) and there are many, so this reads the range
directly with pread rather than opening a tar index.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

_PROCESS_VERSION = re.compile(r"process_version=(?P<rest>.+)$")


@dataclass(frozen=True)
class WdsRef:
    """A byte range inside one local tar, plus the codec it holds."""

    relative_path: str
    offset: int
    length: int
    audio_format: str

    @property
    def shard(self) -> str:
        return Path(self.relative_path).name


class WdsResolveError(ValueError):
    """The URI does not name a resolvable byte range."""


def parse_wds_uri(uri: str) -> WdsRef:
    parsed = urlparse(uri)
    if parsed.scheme != "wds":
        raise WdsResolveError(f"not a wds:// URI: {uri!r}")

    # urlparse puts the first path segment in netloc for wds://unist/...,
    # so the path has to be reassembled before the marker is searched for.
    whole = f"{parsed.netloc}{parsed.path}"
    match = _PROCESS_VERSION.search(whole)
    if match is None:
        raise WdsResolveError(f"no process_version= segment in {uri!r}")

    query = parse_qs(parsed.query)
    try:
        offset = int(query["offset"][0])
        length = int(query["length"][0])
    except (KeyError, IndexError, ValueError) as exc:
        raise WdsResolveError(f"missing or malformed offset/length in {uri!r}") from exc
    if offset < 0 or length <= 0:
        raise WdsResolveError(f"non-positive byte range in {uri!r}")

    return WdsRef(
        relative_path=match.group("rest"),
        offset=offset,
        length=length,
        audio_format=(query.get("format") or ["flac"])[0],
    )


def resolve_path(ref: WdsRef, audio_root: str | Path) -> Path:
    """``WDS_AUDIO_ROOT`` points at ``speech/``, not at a ``rankNN`` directory."""
    return Path(audio_root) / ref.relative_path


def read_range(ref: WdsRef, audio_root: str | Path) -> bytes:
    path = resolve_path(ref, audio_root)
    with path.open("rb") as handle:
        handle.seek(ref.offset)
        payload = handle.read(ref.length)
    if len(payload) != ref.length:
        # A short read means the tar is truncated or the manifest disagrees
        # with it; decoding the prefix would silently yield clipped audio.
        raise WdsResolveError(
            f"{path}: wanted {ref.length} bytes at {ref.offset}, got {len(payload)}"
        )
    return payload


def read_audio(ref: WdsRef, audio_root: str | Path) -> tuple[np.ndarray, int]:
    """Decode the range to mono float32 and its sample rate."""
    waveform, sample_rate = sf.read(
        io.BytesIO(read_range(ref, audio_root)), dtype="float32"
    )
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    return waveform, int(sample_rate)


def available_shards(audio_root: str | Path) -> set[str]:
    """Tar basenames actually present locally.

    Only a subset of each manifest's shards was fetched, so a dataset built
    from a manifest has to skip the rest rather than fail on them.
    """
    return {path.name for path in Path(audio_root).rglob("*.tar")}
