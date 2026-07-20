# LLM Compression Research System

This repository is an **experimental** architecture-aware LLM compression research toolkit. It deliberately keeps the public API pre-freeze until measured cross-model evidence identifies which representations deserve packaging.

## Current implemented slice

- Safe input inspection for local safetensors files/directories and GGUF magic validation, without executing remote model code.
- Complete byte accounting that includes payload, representation metadata, and container overhead.
- Deterministic synthetic tensor screening for scalar quantization and additive binary-basis baselines.
- Append-only JSONL experiment ledger utilities.
- Initial research registries for families, claims, and blocked routes.
- CLI entry point: `llmcompress inspect`, `llmcompress synthetic-screen`, `llmcompress archive-measure`, and `llmcompress synthetic-report`, and `llmcompress synthetic-frontier`, and `llmcompress audit-hf`, and `llmcompress tensor-screen`.
- Bounded model-panel preflight, report-bundle schema, distribution metrics, archive measurements, tensor diagnostics, architecture/format/runtime interfaces, metadata-only Hugging Face directory audits, real safetensors tensor-level screens, and a research-only experimental tensor container with verified round trips.

## Lossless terminology

Reports must never use "lossless" without qualification:

- **Bit-exact reversible file compression**: decompression reproduces original bytes or tensor values; disk size is reported separately from resident memory.
- **Strict task/distribution near-lossless compression**: relative perplexity increase <= 0.5%, aggregate benchmark change within 0.5 percentage points, no primary benchmark loss > 1 point, and no material behavioral regression.
- **Practical task/distribution near-lossless compression**: relative perplexity increase <= 1%, aggregate benchmark change within one point, no primary benchmark loss > 2 points, and no material behavioral regression.
- **High retention**: at least 98% aggregate benchmark retention with no severe category-level regression.
- **Maximum usable compression**: at least 95% aggregate retention with stable coding, reasoning, instruction, and assistant behavior.

## Quick start

```bash
python -m pip install -e .[test]
llmcompress synthetic-screen --kind gaussian --rows 64 --cols 64
llmcompress archive-measure README.md --codecs gzip zlib
llmcompress synthetic-report --kind outlier --rows 16 --cols 16 --output reports/synthetic_pass1
python experiments/make_local_tiny_model.py --output experiments/local_tiny_model
llmcompress tensor-screen experiments/local_tiny_model --output reports/local_tiny_tensor_screen --max-tensors 7
llmcompress synthetic-frontier --rows 16 --cols 16 --seeds 0 1 --output reports/synthetic_frontier_pass3
pytest
```

## Source references audited for this slice

- GGUF is treated as a deployment container and inspected conservatively against the official ggml GGUF specification.
- Safetensors is used as the preferred safe tensor format because its documented design avoids pickle execution and supports fast tensor storage.
- GPTQ and AWQ are registered as established controls to integrate rather than weakly reimplement.
