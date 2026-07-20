from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


QWEN_SMOKE_CODE = r'''
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

started = time.perf_counter()
model_id = {model_id!r}
messages = [{{"role": "user", "content": {prompt!r}}}]
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map={device_map!r})
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens={max_new_tokens})
text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
print(json.dumps({{
    "status": "completed",
    "model_id": model_id,
    "device": str(model.device),
    "cuda_available": bool(torch.cuda.is_available()),
    "prompt": {prompt!r},
    "generated_text": text,
    "elapsed_seconds": time.perf_counter() - started,
}}, sort_keys=True))
'''


def run_transformers_qwen_smoke(
    *,
    output_dir: str | Path,
    model_id: str = "Qwen/Qwen3-0.6B",
    prompt: str = "Who are you?",
    max_new_tokens: int = 40,
    device_map: str = "auto",
    timeout_seconds: int = 900,
    dry_run: bool = False,
) -> dict[str, object]:
    """Execute the user-requested transformers smoke test with structured output.

    The subprocess keeps failures/timeouts as explicit run artifacts instead of
    hanging the research pipeline silently. It uses the same AutoTokenizer and
    AutoModelForCausalLM path requested for Qwen.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    code = QWEN_SMOKE_CODE.format(model_id=model_id, prompt=prompt, max_new_tokens=max_new_tokens, device_map=device_map)
    script = out / "qwen_transformers_smoke.py"
    script.write_text(code, encoding="utf-8")
    command = [sys.executable, str(script)]
    if dry_run:
        payload = {"status": "dry_run", "command": command, "script": str(script), "model_id": model_id}
        (out / "qwen_smoke.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return payload
    with tempfile.NamedTemporaryFile("w+", delete=False) as stdout_file, tempfile.NamedTemporaryFile("w+", delete=False) as stderr_file:
        stdout_path = Path(stdout_file.name)
        stderr_path = Path(stderr_file.name)
        timed_out = False
        returncode: int | None
        try:
            process = subprocess.run(command, stdout=stdout_file, stderr=stderr_file, timeout=timeout_seconds, check=False)
            returncode = process.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = None
    stdout = stdout_path.read_text(encoding="utf-8")
    stderr = stderr_path.read_text(encoding="utf-8")
    payload: dict[str, object]
    if timed_out:
        payload = {
            "status": "timeout",
            "model_id": model_id,
            "timeout_seconds": timeout_seconds,
            "stdout_tail": stdout[-4000:],
            "stderr_tail": stderr[-4000:],
            "command": command,
        }
    elif returncode == 0 and stdout.strip():
        payload = json.loads(stdout.strip().splitlines()[-1])
    else:
        payload = {
            "status": "failed",
            "model_id": model_id,
            "returncode": returncode,
            "stdout_tail": stdout[-4000:],
            "stderr_tail": stderr[-4000:],
            "command": command,
        }
    (out / "qwen_smoke.stdout.txt").write_text(stdout, encoding="utf-8")
    (out / "qwen_smoke.stderr.txt").write_text(stderr, encoding="utf-8")
    (out / "qwen_smoke.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
