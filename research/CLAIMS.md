# Claims Register

## Verified facts

- The repository started this run with only `README.md`, so no prior Qwen artifacts were present in this checkout to inspect.
- The current machine has 3 x86_64 CPUs, approximately 17 GiB RAM, no visible `nvidia-smi` GPU, and approximately 29 GiB free disk at startup.

## Measured results

- `llmcompress synthetic-screen` executes deterministic synthetic tensor screens and appends JSONL ledger events.
- `llmcompress tensor-screen` executed on `experiments/local_tiny_model`, a generated Hugging Face-style safetensors directory, and can write tensor-level reconstruction results; generated reports are intentionally excluded from Git.
- Unit tests cover byte accounting, deterministic representation fitting, safetensors header inspection, CLI ledger writes, experimental artifact round trips, report generation, safe HF metadata auditing, and safetensors tensor screens.

## Hypotheses

- Additive binary bases should be falsified early on heavy-tailed/outlier tensors when scalar quantization achieves lower error at matched complete bpw.
- Embedding/output-head tensors may set a near-one-bit floor because aliases and row-lookup/output-projection constraints reduce freedom.

## Uncertainties

- No high-precision Qwen3 or cross-family remote model has been downloaded or evaluated in this limited run.
- The user-requested `transformers` path for `Qwen/Qwen3-0.6B` was executed and failed at `AutoTokenizer.from_pretrained` with HTTP proxy 403, so remote model acquisition is environment-blocked here.
- No GGUF quantization baseline has been measured yet; GGUF support is currently inspection-only.
