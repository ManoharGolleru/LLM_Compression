from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


class UnsupportedFormatError(ValueError):
    pass


@dataclass(frozen=True)
class FormatCapability:
    name: str
    extensions: tuple[str, ...]
    can_inspect: bool
    can_optimize_from: bool
    can_export_deployable: bool
    notes: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["extensions"] = list(self.extensions)
        return data


class FormatRegistry:
    def __init__(self) -> None:
        self._capabilities = {
            ".safetensors": FormatCapability("safetensors", (".safetensors",), True, True, False, "high-precision tensors when accompanied by architecture metadata"),
            ".gguf": FormatCapability("gguf", (".gguf",), True, False, False, "inspection-only until full metadata and quantization parsing are implemented"),
            ".llmc-tensor": FormatCapability("experimental_tensor", (".llmc-tensor",), True, False, False, "research-only artifact; not deployable"),
        }

    def capability_for_path(self, path: str | Path) -> FormatCapability:
        suffix = Path(path).suffix.lower()
        if suffix not in self._capabilities:
            raise UnsupportedFormatError(f"unsupported format suffix: {suffix or '<none>'}")
        return self._capabilities[suffix]

    def matrix(self) -> list[dict[str, object]]:
        return [capability.to_dict() for capability in self._capabilities.values()]
