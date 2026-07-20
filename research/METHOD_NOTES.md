# Method Notes and Current Falsification Gates

## Scalar symmetric grids

Objective for a tensor `W` with bit width `b > 1`:

```text
scale = max(abs(W)) / (2^(b-1)-1)
Q = clip(round(W / scale), -levels, levels)
W_hat = scale * Q
```

Complete storage includes packed integer payload plus scale, shape, dtype, and container metadata. This is an RTN-style baseline only; it is not a substitute for GPTQ/AWQ/HQQ/llama.cpp baselines.

## Additive binary bases

Greedy objective currently implemented:

```text
R_0 = W
for j in 1..k:
  S_j = sign(R_{j-1})
  alpha_j = mean(abs(R_{j-1}))
  W_hat_j = W_hat_{j-1} + alpha_j S_j
  R_j = W - W_hat_j
```

Complete storage includes one sign bit per parameter per basis plus alpha/shape metadata. It is a falsification baseline for near-1-bit routes, not a deployable kernel.

## Current local tensor evidence

The first executable model-style tensor screen used `experiments/local_tiny_model`, a generated Hugging Face-style safetensors directory with Qwen-like tensor names and tied embeddings. This is software integration evidence only, not model-behavior evidence.

Early observation: on the generated tensor panel, 8-bit scalar quantization wins reconstruction error as expected, while additive binary bases can win among candidates below 3 complete bpw on some tensors. This does not establish perplexity or capability preservation.

## Network limitation

A direct Hugging Face Hub metadata query failed with an HTTP proxy 403 in this environment. Remote model-panel execution must be retried in an environment with Hugging Face Hub access or with models pre-staged locally.

## Groupwise symmetric grids

Objective matches symmetric scalar quantization but assigns a separate scale per row/group along the final tensor dimension:

```text
for each group g:
  scale_g = max(abs(W_g)) / (2^(b-1)-1)
  Q_g = clip(round(W_g / scale_g), -levels, levels)
  W_hat_g = scale_g Q_g
```

Hypothesis: tensors with channel or block scale heterogeneity should trade extra scale metadata for lower reconstruction error, especially at 4 bits and above. Falsification condition: if groupwise quantization is dominated by per-tensor scalar quantization at matched complete bpw across representative real tensors, it should remain a control rather than a candidate.

The groupwise pass can write `reports/local_tiny_tensor_screen_groupwise` and `reports/synthetic_frontier_groupwise`. These generated outputs are intentionally excluded from Git and remain tensor/synthetic reconstruction screens only.

## Qwen3-0.6B transformers smoke attempt

The requested `AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")` / `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", device_map="auto")` path was wrapped in `llmcompress qwen-smoke` and executed. The environment reached the transformers loader but failed before config download with `httpx.ProxyError: 403 Forbidden`. The saved artifact was generated under `reports/qwen3_0_6b_smoke/qwen_smoke.json`; generated reports are intentionally excluded from Git.

Advancement rule: rerun the same command in an environment with Hugging Face access or with `Qwen/Qwen3-0.6B` pre-cached locally, then proceed to safetensors inspection, archive measurement, tensor screening, and paired logit/perplexity evaluation.
