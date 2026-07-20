from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from llmcompress.containers import pack_tensor_artifact, unpack_tensor_artifact
from llmcompress.diagnostics import diagnose_tensor
from llmcompress.representations import AdditiveBinaryBases, GroupwiseSymmetricUniformQuantizer, SymmetricUniformQuantizer
from llmcompress.reporting import EvidenceKind, ReportMetric, ReportSection, RunBundle, RunReport, write_json_report, write_markdown_report
from llmcompress.search import screen_tensor


def _synthetic_tensor(kind: str, rows: int, cols: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.normal(size=(rows, cols)).astype(np.float32)
    if kind == "heavy_tail":
        return rng.standard_t(df=2.5, size=(rows, cols)).astype(np.float32)
    if kind == "outlier":
        return (rng.normal(size=(rows, cols)) + rng.choice([0, 8], size=(rows, cols), p=[0.98, 0.02])).astype(np.float32)
    raise ValueError(f"unknown synthetic kind: {kind}")


def _representation_from_name(name: str):
    if name == "additive_binary_bases_1basis":
        return AdditiveBinaryBases(1)
    if name == "additive_binary_bases_2basis":
        return AdditiveBinaryBases(2)
    if name.startswith("groupwise_symmetric_uniform_") and "bit_g" in name:
        bit_text, group_text = name.removeprefix("groupwise_symmetric_uniform_").split("bit_g")
        return GroupwiseSymmetricUniformQuantizer(int(bit_text), int(group_text))
    if name.startswith("symmetric_uniform_") and name.endswith("bit"):
        bits = int(name.removeprefix("symmetric_uniform_").removesuffix("bit"))
        return SymmetricUniformQuantizer(bits)
    raise ValueError(f"cannot reconstruct representation from candidate name: {name}")


def run_synthetic_experiment(
    *,
    output_dir: str | Path,
    kind: str = "gaussian",
    rows: int = 64,
    cols: int = 64,
    seed: int = 0,
) -> dict[str, object]:
    """Run a deterministic synthetic screen and save verified run artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensor = _synthetic_tensor(kind, rows, cols, seed)
    diagnostics = diagnose_tensor(tensor).to_dict()
    scores = screen_tensor(tensor)
    winner = min(scores, key=lambda item: item.mse)
    fitted = _representation_from_name(winner.name).fit(tensor)
    artifact_path = out / "candidate.llmc-tensor"
    artifact = pack_tensor_artifact(
        artifact_path,
        representation=fitted.name,
        original=tensor,
        reconstructed=fitted.reconstructed,
        account=fitted.account,
    )
    unpacked_manifest, unpacked = unpack_tensor_artifact(artifact_path)
    round_trip_ok = bool(np.array_equal(unpacked, fitted.reconstructed))
    payload = {
        "kind": kind,
        "shape": [rows, cols],
        "seed": seed,
        "diagnostics": diagnostics,
        "scores": [asdict(score) for score in scores],
        "selected": asdict(winner),
        "artifact": artifact.to_dict(),
        "unpacked_manifest": unpacked_manifest.to_dict(),
        "round_trip_ok": round_trip_ok,
    }
    (out / "compression.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = RunReport(
        title="Synthetic compression screen",
        bundle=RunBundle(run_id=out.name, command=("llmcompress", "synthetic-report"), inputs={"kind": kind, "rows": rows, "cols": cols, "seed": seed}),
        sections=(
            ReportSection(
                "Selected candidate",
                metrics=(
                    ReportMetric("representation", winner.name, EvidenceKind.MEASURED),
                    ReportMetric("complete bpw", winner.bpw, EvidenceKind.DERIVED, "bits/weight"),
                    ReportMetric("mse", winner.mse, EvidenceKind.MEASURED),
                    ReportMetric("round trip", round_trip_ok, EvidenceKind.MEASURED),
                    ReportMetric("deployable runtime", evidence=EvidenceKind.UNAVAILABLE, notes="experimental tensor container only"),
                ),
            ),
            ReportSection(
                "Tensor diagnostics",
                metrics=tuple(ReportMetric(name, value, EvidenceKind.MEASURED) for name, value in diagnostics.items()),
            ),
        ),
    )
    write_json_report(report, out / "report.json")
    write_markdown_report(report, out / "report.md")
    return payload
