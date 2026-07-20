from __future__ import annotations

import gzip
import lzma
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class ArchiveMeasurement:
    codec: str
    original_bytes: int
    archived_bytes: int
    compression_ratio: float
    compress_seconds: float
    decompress_seconds: float
    round_trip_ok: bool
    value_kind: str = "measured"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _measure(name: str, raw: bytes, compress: Callable[[bytes], bytes], decompress: Callable[[bytes], bytes]) -> ArchiveMeasurement:
    start = time.perf_counter()
    packed = compress(raw)
    compress_seconds = time.perf_counter() - start
    start = time.perf_counter()
    unpacked = decompress(packed)
    decompress_seconds = time.perf_counter() - start
    original = len(raw)
    archived = len(packed)
    return ArchiveMeasurement(
        codec=name,
        original_bytes=original,
        archived_bytes=archived,
        compression_ratio=(original / archived) if archived else 0.0,
        compress_seconds=compress_seconds,
        decompress_seconds=decompress_seconds,
        round_trip_ok=unpacked == raw,
    )


def measure_archives(path: str | Path, codecs: tuple[str, ...] = ("gzip", "zlib", "lzma")) -> list[ArchiveMeasurement]:
    """Measure bit-exact reversible file compression on a local artifact.

    This is intentionally archive-only: it says nothing about resident inference
    memory or task/distribution preservation.
    """
    raw = Path(path).read_bytes()
    registry: dict[str, tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]] = {
        "gzip": (gzip.compress, gzip.decompress),
        "zlib": (zlib.compress, zlib.decompress),
        "lzma": (lzma.compress, lzma.decompress),
    }
    unknown = sorted(set(codecs) - set(registry))
    if unknown:
        raise ValueError(f"unknown archive codec(s): {unknown}")
    return [_measure(name, raw, *registry[name]) for name in codecs]
