# Report and run bundle schema

`llmcompress.reporting` emits bounded JSON and Markdown reports for experiment runs.
Every metric includes an `evidence` label so readers can distinguish hard measurements
from calculations, estimates, and missing data.

## Evidence labels

- `measured`: observed directly from an artifact, benchmark, or completed run.
- `derived`: computed from measured values, for example effective bits per weight.
- `projected`: estimated before direct measurement; must not be presented as a result.
- `unavailable`: intentionally missing; JSON values are `null`, Markdown values render as `—`.

## Run bundle v1

```json
{
  "schema_version": "run-bundle/v1",
  "run_id": "run-1",
  "command": ["llmcompress", "synthetic-screen"],
  "inputs": {"seed": 0},
  "artifacts": {"ledger": "research/EXPERIMENT_LEDGER.jsonl"}
}
```

## Report v1

```json
{
  "schema_version": "llmcompress-report/v1",
  "title": "Synthetic compression report",
  "bundle": {"schema_version": "run-bundle/v1"},
  "sections": [
    {
      "title": "Accounting",
      "metrics": [
        {"name": "encoded bytes", "value": 128, "evidence": "measured", "unit": "bytes"},
        {"name": "perplexity delta", "value": null, "evidence": "unavailable"}
      ],
      "notes": []
    }
  ]
}
```

Report writers apply default bounds for section count, metrics per section, string length,
and total output bytes. Callers may pass `ReportBounds` to tighten those limits.
