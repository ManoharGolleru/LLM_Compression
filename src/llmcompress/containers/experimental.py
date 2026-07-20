from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llmcompress.accounting import ByteAccount

MAGIC = b"LLMCOMPRESS_EXPERIMENTAL_TENSOR_V1\n"


@dataclass(frozen=True)
class ExperimentalTensorArtifact:
    """Manifest for a non-deployable experimental tensor artifact.

    This container records the exact hard reconstruction that was evaluated. It is
    intentionally not a runtime/deployable format and must not be mislabeled as GGUF.
    """

    representation: str
    original_shape: tuple[int, ...]
    original_dtype: str
    reconstructed_dtype: str
    account: ByteAccount
    sha256_reconstructed: str
    value_kind: str = "measured"
    deployable: bool = False
    format_version: str = "experimental-tensor/v1"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["original_shape"] = list(self.original_shape)
        return data


def _sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def pack_tensor_artifact(
    path: str | Path,
    *,
    representation: str,
    original: np.ndarray,
    reconstructed: np.ndarray,
    account: ByteAccount,
) -> ExperimentalTensorArtifact:
    """Atomically write a research-only artifact and return its manifest."""
    orig = np.asarray(original)
    rec = np.asarray(reconstructed)
    if orig.shape != rec.shape:
        raise ValueError(f"shape mismatch: original {orig.shape} != reconstructed {rec.shape}")
    artifact = ExperimentalTensorArtifact(
        representation=representation,
        original_shape=tuple(int(x) for x in orig.shape),
        original_dtype=str(orig.dtype),
        reconstructed_dtype=str(rec.dtype),
        account=account,
        sha256_reconstructed=_sha256_array(rec),
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=str(target.parent), delete=False) as tmp:
        tmp.write(MAGIC)
        manifest = json.dumps(artifact.to_dict(), sort_keys=True).encode("utf-8")
        tmp.write(len(manifest).to_bytes(8, "little"))
        tmp.write(manifest)
        np.save(tmp, rec, allow_pickle=False)
        tmp_path = Path(tmp.name)
    tmp_path.replace(target)
    return artifact


def unpack_tensor_artifact(path: str | Path) -> tuple[ExperimentalTensorArtifact, np.ndarray]:
    """Read a research-only artifact and verify the reconstructed payload hash."""
    with Path(path).open("rb") as f:
        magic = f.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError("not an llmcompress experimental tensor artifact")
        size = int.from_bytes(f.read(8), "little")
        if size <= 0 or size > 10_000_000:
            raise ValueError("invalid experimental artifact manifest length")
        raw_manifest = f.read(size)
        data = json.loads(raw_manifest)
        account = ByteAccount(**data["account"])
        artifact = ExperimentalTensorArtifact(
            representation=data["representation"],
            original_shape=tuple(data["original_shape"]),
            original_dtype=data["original_dtype"],
            reconstructed_dtype=data["reconstructed_dtype"],
            account=account,
            sha256_reconstructed=data["sha256_reconstructed"],
            value_kind=data.get("value_kind", "measured"),
            deployable=bool(data.get("deployable", False)),
            format_version=data.get("format_version", "experimental-tensor/v1"),
        )
        array = np.load(f, allow_pickle=False)
    if tuple(array.shape) != artifact.original_shape:
        raise ValueError("artifact payload shape does not match manifest")
    if str(array.dtype) != artifact.reconstructed_dtype:
        raise ValueError("artifact payload dtype does not match manifest")
    if _sha256_array(array) != artifact.sha256_reconstructed:
        raise ValueError("artifact payload hash does not match manifest")
    return artifact, array
