from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def write_local_tiny_model(output: str | Path, seed: int = 42) -> Path:
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "toy-qwen-like",
                "architectures": ["ToyCausalLM"],
                "tie_word_embeddings": True,
                "vocab_size": 16,
                "hidden_size": 8,
                "num_hidden_layers": 2,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 128, "chat_template": None}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rng = np.random.default_rng(seed)
    tensors = {
        "model.embed_tokens.weight": rng.normal(0, 0.2, (16, 8)).astype("float32"),
        "layers.0.self_attn.q_proj.weight": rng.normal(0, 0.1, (8, 8)).astype("float32"),
        "layers.0.self_attn.k_proj.weight": rng.normal(0, 0.1, (8, 8)).astype("float32"),
        "layers.0.mlp.down_proj.weight": (rng.standard_t(2.5, (8, 16)) * 0.08).astype("float32"),
        "layers.1.self_attn.q_proj.weight": rng.normal(0, 0.1, (8, 8)).astype("float32"),
        "layers.1.mlp.down_proj.weight": (rng.normal(0, 0.08, (8, 16)) + rng.choice([0, 1.5], (8, 16), p=[0.98, 0.02])).astype("float32"),
        "model.norm.weight": np.ones((8,), dtype="float32"),
    }
    save_file(tensors, root / "model.safetensors", metadata={"format": "np"})
    return root


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a deterministic tiny HF-style safetensors model for tests and demos.")
    parser.add_argument("--output", default="experiments/local_tiny_model")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(write_local_tiny_model(args.output, args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
