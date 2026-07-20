# Experiments

Generated model files and run outputs are intentionally not committed.

Use the local tiny-model generator when you need a deterministic Hugging Face-style
safetensors directory for integration checks:

```bash
python experiments/make_local_tiny_model.py --output experiments/local_tiny_model
llmcompress audit-hf experiments/local_tiny_model
llmcompress tensor-screen experiments/local_tiny_model --output reports/local_tiny_tensor_screen --max-tensors 7
```

For real Qwen work, run `llmcompress qwen-smoke` or pre-stage a Hugging Face model
under `models/` and keep downloaded weights out of Git.
