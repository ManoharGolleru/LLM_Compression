from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from safetensors import safe_open

from llmcompress.architectures import HuggingFaceDirectoryAdapter, classify_tensor_role
from llmcompress.diagnostics import diagnose_tensor
from llmcompress.reporting import EvidenceKind, ReportMetric, ReportSection, RunBundle, RunReport, write_json_report, write_markdown_report
from llmcompress.search import screen_tensor


def _iter_safetensors_files(model_dir: Path) -> list[Path]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no safetensors files found in {model_dir}")
    return files



def _load_tensor(path: Path, name: str) -> np.ndarray:
    with safe_open(path, framework="pt", device="cpu") as handle:
        tensor = handle.get_tensor(name)

    return tensor.float().numpy()


def run_safetensors_tensor_experiment(
    *,
    model_dir: str | Path,
    output_dir: str | Path,
    max_tensors: int = 12,
) -> dict[str, object]:
    """Run a tensor-level compression screen on real safetensors weights.

    This is a Stage 2 tensor experiment. It must not be interpreted as complete
    model quality or behavior preservation.
    """
    root = Path(model_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit = HuggingFaceDirectoryAdapter(root).inspect().to_dict()
    results: list[dict[str, object]] = []
    for shard in _iter_safetensors_files(root):
        with safe_open(shard, framework="np") as handle:
            names = list(handle.keys())
        for name in names:
            if len(results) >= max_tensors:
                break
            tensor = _load_tensor(shard, name)
            diagnostics = diagnose_tensor(tensor).to_dict()
            scores = [asdict(score) for score in screen_tensor(tensor)]
            role = str(classify_tensor_role(name))
            results.append({
                "tensor": name,
                "shard": shard.name,
                "role": role,
                "shape": list(tensor.shape),
                "diagnostics": diagnostics,
                "scores": scores,
                "best_by_error": min(scores, key=lambda item: item["mse"]),
                "best_under_3bpw": min((s for s in scores if s["bpw"] <= 3.0), key=lambda item: item["mse"], default=None),
            })
        if len(results) >= max_tensors:
            break
    payload = {
        "protocol": "safetensors-tensor-screen/v1",
        "model_dir": str(root),
        "audit": audit,
        "max_tensors": max_tensors,
        "results": results,
        "value_kind": "measured",
        "scope": "real safetensors tensor reconstruction only; no complete-model quality claim",
    }
    (out / "tensor_screen.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sections = [
        ReportSection(
            "Model audit",
            metrics=(
                ReportMetric("architecture", audit["architecture"], EvidenceKind.MEASURED),
                ReportMetric("supported", audit["supported"], EvidenceKind.MEASURED),
                ReportMetric("parameter_count", audit["parameter_count"], EvidenceKind.DERIVED),
            ),
            notes=(payload["scope"],),
        )
    ]
    for item in results:
        best = item["best_by_error"]
        under = item["best_under_3bpw"]
        sections.append(
            ReportSection(
                f"{item['role']}::{item['tensor']}",
                metrics=(
                    ReportMetric("best error representation", best["name"], EvidenceKind.MEASURED),
                    ReportMetric("best error bpw", best["bpw"], EvidenceKind.DERIVED, "bits/weight"),
                    ReportMetric("best error mse", best["mse"], EvidenceKind.MEASURED),
                    ReportMetric("best <=3bpw representation", None if under is None else under["name"], EvidenceKind.UNAVAILABLE if under is None else EvidenceKind.MEASURED),
                    ReportMetric("tail mass 3sigma", item["diagnostics"]["tail_mass_3sigma"], EvidenceKind.MEASURED),
                ),
            )
        )
    report = RunReport(
        title="Safetensors tensor compression screen",
        bundle=RunBundle(run_id=out.name, command=("llmcompress", "tensor-screen"), inputs={"model_dir": str(root), "max_tensors": max_tensors}),
        sections=tuple(sections),
    )
    write_json_report(report, out / "tensor_screen.report.json")
    write_markdown_report(report, out / "tensor_screen.report.md")
    return payload
