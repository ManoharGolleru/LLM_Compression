from __future__ import annotations

import argparse
import json
import numpy as np

from llmcompress.api import run_synthetic_experiment, run_synthetic_frontier
from llmcompress.architectures import HuggingFaceDirectoryAdapter
from llmcompress.archive import measure_archives
from llmcompress.experiments import run_safetensors_tensor_experiment, run_transformers_qwen_smoke
from llmcompress.inspection import inspect_path
from llmcompress.research.ledger import LedgerEvent, append_event
from llmcompress.search import screen_tensor


def _cmd_inspect(args: argparse.Namespace) -> int:
    result = inspect_path(args.model)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_synthetic(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    if args.kind == "gaussian":
        tensor = rng.normal(size=(args.rows, args.cols)).astype(np.float32)
    elif args.kind == "heavy_tail":
        tensor = rng.standard_t(df=2.5, size=(args.rows, args.cols)).astype(np.float32)
    else:
        tensor = (rng.normal(size=(args.rows, args.cols)) + rng.choice([0, 8], size=(args.rows, args.cols), p=[0.98, 0.02])).astype(np.float32)
    scores = [s.__dict__ for s in screen_tensor(tensor)]
    config = {k: v for k, v in vars(args).items() if k != "func"}
    event = LedgerEvent("synthetic_screen", "completed", {"config": config, "scores": scores})
    append_event(args.ledger, event)
    print(json.dumps({"scores": scores, "ledger": args.ledger}, indent=2, sort_keys=True))
    return 0


def _cmd_archive(args: argparse.Namespace) -> int:
    results = [r.to_dict() for r in measure_archives(args.path, tuple(args.codecs))]
    print(json.dumps({"archive": results}, indent=2, sort_keys=True))
    return 0


def _cmd_synthetic_report(args: argparse.Namespace) -> int:
    result = run_synthetic_experiment(output_dir=args.output, kind=args.kind, rows=args.rows, cols=args.cols, seed=args.seed)
    print(json.dumps({"output": args.output, "selected": result["selected"], "round_trip_ok": result["round_trip_ok"]}, indent=2, sort_keys=True))
    return 0


def _cmd_synthetic_frontier(args: argparse.Namespace) -> int:
    result = run_synthetic_frontier(output_dir=args.output, kinds=tuple(args.kinds), seeds=tuple(args.seeds), rows=args.rows, cols=args.cols)
    print(json.dumps({"output": args.output, "runs": len(result["results"]), "scope": result["scope"]}, indent=2, sort_keys=True))
    return 0


def _cmd_audit_hf(args: argparse.Namespace) -> int:
    report = HuggingFaceDirectoryAdapter(args.model_dir).inspect()
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_tensor_screen(args: argparse.Namespace) -> int:
    result = run_safetensors_tensor_experiment(model_dir=args.model_dir, output_dir=args.output, max_tensors=args.max_tensors)
    print(json.dumps({"output": args.output, "tensors": len(result["results"]), "scope": result["scope"]}, indent=2, sort_keys=True))
    return 0


def _cmd_qwen_smoke(args: argparse.Namespace) -> int:
    result = run_transformers_qwen_smoke(output_dir=args.output, model_id=args.model_id, prompt=args.prompt, max_new_tokens=args.max_new_tokens, timeout_seconds=args.timeout_seconds, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmcompress", description="Experimental LLM compression research toolkit")
    sub = p.add_subparsers(required=True)
    inspect = sub.add_parser("inspect", help="Inspect supported model/container inputs without executing remote code")
    inspect.add_argument("model")
    inspect.set_defaults(func=_cmd_inspect)
    synth = sub.add_parser("synthetic-screen", help="Run deterministic synthetic matrix compression gates")
    synth.add_argument("--kind", choices=["gaussian", "heavy_tail", "outlier"], default="gaussian")
    synth.add_argument("--rows", type=int, default=64)
    synth.add_argument("--cols", type=int, default=64)
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--ledger", default="research/EXPERIMENT_LEDGER.jsonl")
    synth.set_defaults(func=_cmd_synthetic)
    archive = sub.add_parser("archive-measure", help="Measure bit-exact reversible file compression separately from resident memory")
    archive.add_argument("path")
    archive.add_argument("--codecs", nargs="+", default=["gzip", "zlib", "lzma"])
    archive.set_defaults(func=_cmd_archive)
    report = sub.add_parser("synthetic-report", help="Run a deterministic synthetic screen and write compression/report artifacts")
    report.add_argument("--kind", choices=["gaussian", "heavy_tail", "outlier"], default="gaussian")
    report.add_argument("--rows", type=int, default=64)
    report.add_argument("--cols", type=int, default=64)
    report.add_argument("--seed", type=int, default=0)
    report.add_argument("--output", default="reports/synthetic_run")
    report.set_defaults(func=_cmd_synthetic_report)
    frontier = sub.add_parser("synthetic-frontier", help="Run a deterministic multi-distribution synthetic frontier screen")
    frontier.add_argument("--kinds", nargs="+", default=["gaussian", "heavy_tail", "outlier"], choices=["gaussian", "heavy_tail", "outlier"])
    frontier.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    frontier.add_argument("--rows", type=int, default=64)
    frontier.add_argument("--cols", type=int, default=64)
    frontier.add_argument("--output", default="reports/synthetic_frontier")
    frontier.set_defaults(func=_cmd_synthetic_frontier)
    audit = sub.add_parser("audit-hf", help="Safely audit a local Hugging Face safetensors model directory without loading model code")
    audit.add_argument("model_dir")
    audit.set_defaults(func=_cmd_audit_hf)
    tensor = sub.add_parser("tensor-screen", help="Run tensor-level screens on local Hugging Face safetensors weights")
    tensor.add_argument("model_dir")
    tensor.add_argument("--output", default="reports/tensor_screen")
    tensor.add_argument("--max-tensors", type=int, default=12)
    tensor.set_defaults(func=_cmd_tensor_screen)
    qwen = sub.add_parser("qwen-smoke", help="Run the requested transformers AutoTokenizer/AutoModelForCausalLM Qwen smoke test")
    qwen.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    qwen.add_argument("--prompt", default="Who are you?")
    qwen.add_argument("--max-new-tokens", type=int, default=40)
    qwen.add_argument("--timeout-seconds", type=int, default=900)
    qwen.add_argument("--output", default="reports/qwen_smoke")
    qwen.add_argument("--dry-run", action="store_true")
    qwen.set_defaults(func=_cmd_qwen_smoke)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
