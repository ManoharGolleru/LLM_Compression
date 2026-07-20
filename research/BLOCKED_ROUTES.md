# Blocked Routes

| Route | Blocking condition | Evidence needed to reopen |
|---|---|---|
| Qwen3-0.6B complete frontier | The user-requested `transformers` Qwen load failed with HTTP proxy 403 and no pre-staged Qwen3 weights are present. | Provide local high-precision safetensors or run in an environment with Hugging Face access, then record pinned revision/license and run paired perplexity/logit comparison. |
| Hybrid/recurrent and MoE comparison | No executable supported checkpoints selected in this run. | Add audited model-panel config with disk/RAM preflight and tiny integration tests. |
| Stable public API freeze | Research gate not passed. | Established-method frontier plus multiple experimental hard-model tests across at least two dense architectures. |
| Novel GGUF tensor extension | No experimental representation has won scientifically. | Hard representation must beat established deployable baselines and have round-trip/runtime decoder tests. |
