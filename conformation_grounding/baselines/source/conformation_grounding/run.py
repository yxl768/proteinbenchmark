from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

from .baselines import constant, solve
from .io import ROOT, dump, load, read_jsonl, sha256, stamp


def extract_json(text):
    if not isinstance(text, str):
        raise ValueError("model_response_is_not_text")
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[-1].strip() != "```":
            raise ValueError("unterminated_json_fence")
        text = "\n".join(lines[1:-1])
    value = json.loads(text, parse_constant=lambda constant: (_ for _ in ()).throw(ValueError("nonfinite_json")))
    if not isinstance(value, dict):
        raise ValueError("model_response_is_not_object")
    return value


class HFBackend:
    def __init__(self, args):
        import torch
        import transformers
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device allocated. Run HF inference in a GPU job, not on a login node.")
        local = Path(args.model).is_dir()
        if not local and not args.revision:
            raise ValueError("Use a local checkpoint or specify an immutable --revision commit.")
        common = {"trust_remote_code": False, "local_files_only": local}
        if args.revision:
            common["revision"] = args.revision
        config = transformers.AutoConfig.from_pretrained(args.model, **common)
        self.multimodal = hasattr(config, "vision_config")
        factory = transformers.AutoProcessor if self.multimodal else transformers.AutoTokenizer
        self.processor = factory.from_pretrained(args.model, **common)
        model_class = None
        for architecture in config.architectures or []:
            model_class = getattr(transformers, architecture, None)
            if model_class is not None:
                break
        if model_class is None:
            model_class = (getattr(transformers, "AutoModelForMultimodalLM", None)
                           or getattr(transformers, "AutoModelForImageTextToText", None)) if self.multimodal else transformers.AutoModelForCausalLM
        if model_class is None:
            raise RuntimeError("Installed Transformers does not support this model architecture.")
        # Older Tesla GPUs may not implement BF16; choose a supported inference dtype.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = model_class.from_pretrained(args.model, device_map="auto", torch_dtype=dtype, **common).eval()
        self.max_input_tokens = args.max_input_tokens
        self.max_new_tokens = args.max_new_tokens
        self.thinking = args.thinking
        self.metadata = {"torch": torch.__version__, "transformers": transformers.__version__,
                         "model_class": type(self.model).__name__, "cuda": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name(0), "dtype": str(dtype),
                         "resolved_revision": getattr(config, "_commit_hash", None)}
        if local:
            path = Path(args.model).resolve()
            self.metadata["local_checkpoint"] = str(path)
            self.metadata["config_file_hashes"] = {file.name: sha256(file) for file in path.glob("*.json")}
            self.metadata["weight_inventory"] = [{"name": file.name, "bytes": file.stat().st_size}
                                                 for file in path.glob("*.safetensors")]
            self.metadata["weight_sha256_status"] = "not_computed; record with cluster/hash_checkpoint.py before publication"

    def __call__(self, prompt):
        content = [{"type": "text", "text": prompt}] if self.multimodal else prompt
        messages=[{"role":"user","content":content}]
        if getattr(self,"system_instruction",None):
            system_content=[{"type":"text","text":self.system_instruction}] if self.multimodal else self.system_instruction
            messages.insert(0,{"role":"system","content":system_content})
        inputs = self.processor.apply_chat_template(messages,
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            enable_thinking=self.thinking)
        length = inputs["input_ids"].shape[-1]
        if length > self.max_input_tokens:
            raise ValueError(f"input_too_long:{length}; no truncation was performed")
        inputs = inputs.to(self.model.device)
        self.torch.cuda.reset_peak_memory_stats()
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        suffix = generated[0, length:]
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        text = tokenizer.decode(suffix, skip_special_tokens=True)
        if self.thinking and "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
        return text, {"input_tokens": int(length), "output_tokens": len(suffix),
                      "gpu_peak_allocated_bytes": self.torch.cuda.max_memory_allocated()}


class HTTPBackend:
    def __init__(self, args):
        if not args.base_url or not args.model:
            raise ValueError("HTTP mode requires explicit --base-url and --model.")
        self.args = args
        self.metadata = {"endpoint": args.base_url, "model_id": args.model,
                         "server_snapshot": "Must record server checkpoint/version separately."}

    def __call__(self, prompt):
        messages=[{"role":"user","content":prompt}]
        if getattr(self,"system_instruction",None): messages.insert(0,{"role":"system","content":self.system_instruction})
        body = {"model": self.args.model, "messages": messages,
                "temperature": 0, "max_tokens": self.args.max_new_tokens,
                "chat_template_kwargs": {"enable_thinking": self.args.thinking}}
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("CPB_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.args.base_url.rstrip("/") + "/chat/completions",
                  data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=180) as response:
            value = json.load(response)
        return value["choices"][0]["message"]["content"], value.get("usage", {})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=("geometry", "constant_contact", "constant_no_contact", "hf", "http", "hf_fixed_tools", "hf_agent", "http_fixed_tools", "http_agent", "prot2chat"))
    parser.add_argument("--name")
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--base-url")
    parser.add_argument("--variants", default="all")
    parser.add_argument("--max-questions", type=int, default=0, help="0 = all; samples whole A/B question units")
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--request-set", type=str, help="Immutable custom request_set.lock.json; pilot defaults remain unchanged")
    parser.add_argument("--prot2chat-root", type=str)
    parser.add_argument("--tool-protocol",choices=("legacy","strict_json_v2"),default="legacy")
    args = parser.parse_args()
    if args.max_questions < 0:
        parser.error("--max-questions must be nonnegative")
    name = args.name or args.backend
    if args.tool_protocol!="legacy" and args.backend not in ("hf_agent","http_agent"):
        parser.error("Nonlegacy tool protocol applies only to an agent backend")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        parser.error("--name must contain only letters, numbers, underscore, or hyphen")
    lock = load(ROOT / args.request_set) if args.request_set else load(ROOT / "questions" / "requests.lock.json")
    if lock.get("evaluation_authorized") is False and args.backend not in ("geometry","constant_contact","constant_no_contact"):
        parser.error("This candidate holdout is frozen but not approved for model scoring; complete release review first")
    request_path = ROOT / lock["requests_path"] if args.request_set else ROOT / "questions" / "pilot_requests.jsonl"
    requests = read_jsonl(request_path)
    if lock["sha256"] != sha256(request_path):
        raise ValueError("Request checksum mismatch")
    if args.variants != "all":
        variants = set(args.variants.split(","))
        known = {row["variant"] for row in requests}
        if not variants <= known:
            parser.error("Unknown variant")
        requests = [row for row in requests if row["variant"] in variants]
    if args.max_questions:
        questions = sorted({row["question_id"] for row in requests})
        random.Random(20261008).shuffle(questions)
        keep = set(questions[:args.max_questions])
        requests = [row for row in requests if row["question_id"] in keep]
    if not requests:
        raise ValueError("No requests selected")
    directory = ROOT / "runs" / "pilot_v1" / name
    directory.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "name": name, "requests_sha256": lock["sha256"],
              "selected_request_ids": [row["request_id"] for row in requests],
              "seed": 20261008, "temperature": 0, "do_sample": False}
    if args.request_set:
        config["request_set_sha256"] = sha256(ROOT / args.request_set)
    else:
        config.pop("request_set", None)  # Preserve exact old run-config/resume compatibility.
    if args.prot2chat_root is None: config.pop("prot2chat_root",None)
    if args.tool_protocol=="legacy": config.pop("tool_protocol",None)
    config_path = directory / "run_config.json"
    if config_path.exists() and load(config_path) != config:
        raise ValueError("Run name already has different settings; choose a new --name")
    dump(config_path, config)
    path = directory / "responses.jsonl"
    completed = {row["request_id"]: row for row in read_jsonl(path)} if path.exists() else {}
    for row in requests:
        if row["request_id"] in completed and completed[row["request_id"]]["prompt_sha256"] != row["prompt_sha256"]:
            raise ValueError("Resume prompt hash mismatch")
    pending = [row for row in requests if row["request_id"] not in completed]
    if not pending:
        print("All selected requests already completed.")
        return
    if args.backend.startswith("hf"):
        backend = HFBackend(args)
    elif args.backend.startswith("http"):
        backend = HTTPBackend(args)
    elif args.backend == "prot2chat":
        if not args.prot2chat_root: parser.error("Native backend requires --prot2chat-root")
        from .prot2chat_backend import Prot2ChatBackend
        backend = Prot2ChatBackend(args)
    else:
        backend = None
    if args.backend.endswith(("_fixed_tools", "_agent")):
        from .tool_backend import ToolBackend
        backend = ToolBackend(backend, extract_json, "fixed" if args.backend.endswith("_fixed_tools") else "agent",protocol=args.tool_protocol)
    versions = {}
    for package in ("numpy", "biopython", "gemmi"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            # Coordinate inference/evaluation does not parse raw structures.
            versions[package] = None
    dump(directory / "runtime.json", {"started_at_utc": stamp(), "packages": versions,
         "backend": backend.metadata if backend else {"type": "deterministic_control_not_LLM"}})
    with path.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(pending, 1):
            start = time.perf_counter()
            prediction, raw, usage, error = None, None, {}, None
            try:
                if backend is not None:
                    raw, usage = backend(row["prompt"],transport=row.get("transport")) if args.backend == "prot2chat" else backend(row["prompt"])
                    prediction = extract_json(raw)
                elif args.backend == "geometry":
                    prediction = solve(row["prompt"])
                else:
                    prediction = constant(row["prompt"], args.backend == "constant_contact")
            except Exception as exception:
                if hasattr(exception,"usage"): usage=exception.usage
                if hasattr(exception,"raw_response"): raw=exception.raw_response
                error = {"type": type(exception).__name__, "message": str(exception)}
            result = {"request_id": row["request_id"], "prompt_sha256": row["prompt_sha256"],
                      "prediction": prediction, "raw_response": raw, "usage": usage,
                      "elapsed_seconds": time.perf_counter() - start, "error": error, "completed_at_utc": stamp()}
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if index % 100 == 0 or index == len(pending):
                print(f"{name}: {index}/{len(pending)} requests", flush=True)
    dump(directory / "completion.json", {"completed_at_utc": stamp(), "selected_requests": len(requests),
         "responses_sha256": sha256(path)})


if __name__ == "__main__":
    main()
