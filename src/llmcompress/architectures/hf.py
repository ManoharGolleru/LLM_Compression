from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmcompress.architectures.interfaces import ArchitectureReport, classify_tensor_role
from llmcompress.inspection import inspect_path


@dataclass(frozen=True)
class HuggingFaceDirectoryAdapter:
    """Safe metadata-only adapter for local Hugging Face model directories.

    It reads JSON metadata and safetensors headers only. It does not import model
    classes, execute remote code, or load tensor payloads.
    """

    path: str | Path
    architecture: str = "huggingface"

    def _json_file(self, name: str) -> dict[str, Any] | None:
        file_path = Path(self.path) / name
        if not file_path.exists():
            return None
        return json.loads(file_path.read_text(encoding="utf-8"))

    def inspect(self) -> ArchitectureReport:
        root = Path(self.path)
        config = self._json_file("config.json") or {}
        tokenizer_config = self._json_file("tokenizer_config.json")
        warnings: list[str] = []
        if not config:
            warnings.append("missing config.json")
        if tokenizer_config is None:
            warnings.append("missing tokenizer_config.json")
        inspection = inspect_path(root)
        roles = {tensor.name: classify_tensor_role(tensor.name) for tensor in inspection.tensors}
        arch_list = config.get("architectures") or []
        model_type = config.get("model_type") or (arch_list[0] if arch_list else "unknown")
        tied = config.get("tie_word_embeddings")
        if tied is None:
            tensor_names = set(roles)
            tied = "lm_head.weight" not in tensor_names and any("embed" in name.lower() for name in tensor_names)
            warnings.append("tie_word_embeddings missing; inferred from tensor names")
        warnings.extend(inspection.warnings)
        return ArchitectureReport(
            architecture=str(model_type),
            supported=bool(config and inspection.tensors),
            parameter_count=inspection.parameter_count,
            tied_embeddings=bool(tied),
            tensor_roles=roles,
            warnings=tuple(warnings),
        )
