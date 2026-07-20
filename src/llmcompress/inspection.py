from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int] | None = None

    @property
    def parameters(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass(frozen=True)
class ModelInspection:
    path: str
    input_format: str
    file_bytes: int
    tensors: tuple[TensorInfo, ...]
    warnings: tuple[str, ...]

    @property
    def parameter_count(self) -> int:
        return sum(t.parameters for t in self.tensors)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["parameter_count"] = self.parameter_count
        return data


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if n <= 0 or n > 100_000_000:
            raise ValueError(f"invalid safetensors header length: {n}")
        return json.loads(f.read(n)), 8 + n


def inspect_path(path: str | os.PathLike[str]) -> ModelInspection:
    p = Path(path)
    if p.is_dir():
        safes = sorted(p.glob("*.safetensors"))
        if not safes:
            return ModelInspection(str(p), "directory", 0, (), ("no safetensors shards found",))
        tensors: list[TensorInfo] = []
        size = 0
        warnings: list[str] = []
        for shard in safes:
            header, _ = _read_safetensors_header(shard)
            size += shard.stat().st_size
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                tensors.append(TensorInfo(name, meta["dtype"], tuple(meta["shape"]), tuple(meta.get("data_offsets", ())) or None))
        return ModelInspection(str(p), "hf_safetensors_directory", size, tuple(tensors), tuple(warnings))
    if p.suffix == ".safetensors":
        header, _ = _read_safetensors_header(p)
        tensors = tuple(
            TensorInfo(name, meta["dtype"], tuple(meta["shape"]), tuple(meta.get("data_offsets", ())) or None)
            for name, meta in header.items() if name != "__metadata__"
        )
        return ModelInspection(str(p), "safetensors", p.stat().st_size, tensors, ())
    if p.suffix == ".gguf":
        with p.open("rb") as f:
            magic = f.read(4)
        warnings = () if magic == b"GGUF" else ("bad GGUF magic",)
        return ModelInspection(str(p), "gguf", p.stat().st_size, (), warnings)
    raise ValueError(f"unsupported input format for {p}")
