"""Finite geometry tools over supplied coordinates only: no FS/network/labels."""
from __future__ import annotations
import json
import math
import hashlib
from pathlib import Path
from .prompts import SINGLE_INSTRUCTION, parse_payload

STRICT_SYSTEM = (
    "This is an interactive JSON-only geometry-tool protocol. Output exactly ONE JSON object and stop. "
    "No prose, explanations, calculations, markdown or simulated tool results. "
    "Choose either a tool request or a final answer, not both. "
    "Tool request: {\"action\":\"call_tool\",\"tool\":\"measure_distance\",\"arguments\":{\"atom_pair\":[\"atom1\",\"atom2\"]}} "
    "or {\"action\":\"call_tool\",\"tool\":\"get_atom\",\"arguments\":{\"atom\":\"atom1\"}}. "
    "Use the actual identifiers in query_atoms, not these placeholders. "
    "A tool request is not an answer; wait for the externally verified tool result. "
    "Final answer is the answer/evidence/confidence/abstain object specified in the task, without an action wrapper. "
    "If a previous response caused a format error, comply with this protocol on the next call. "
    "Maximum three model calls including format failures and retries."
)

class ToolBackendError(ValueError):
    def __init__(self,message,usage,raw_response=None):
        super().__init__(message)
        self.usage=usage
        self.raw_response=raw_response

def execute_tool(payload, name, arguments):
    if not isinstance(arguments, dict): raise ValueError("Tool arguments must be an object")
    coordinates = payload.get("coordinates", {})
    if name == "get_atom":
        if set(arguments) != {"atom"}: raise ValueError("Unknown arguments")
        atom = arguments["atom"]
        if not isinstance(atom, str): raise ValueError("Invalid atom identifier")
        return {"atom": atom, "coordinate_angstrom": coordinates.get(atom)}
    if name != "measure_distance" or set(arguments) != {"atom_pair"}:
        raise ValueError("Unsupported tool or arguments")
    atoms = arguments["atom_pair"]
    if not isinstance(atoms, list) or len(atoms) != 2 or not all(isinstance(x, str) for x in atoms):
        raise ValueError("Exactly two atom identifiers required")
    xyz = [coordinates.get(atom) for atom in atoms]
    if any(x is None for x in xyz): return {"atom_pair": atoms, "distance_angstrom": None, "error": "missing_atom"}
    if any(not isinstance(x, list) or len(x) != 3 or any(not isinstance(v, (int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in x) for x in xyz):
        raise ValueError("Invalid coordinates")
    return {"atom_pair": atoms, "distance_angstrom": math.sqrt(sum((a-b)**2 for a,b in zip(*xyz)))}

class ToolBackend:
    def __init__(self, model, parse_json, mode, max_rounds=3, protocol="legacy"):
        self.model, self.parse_json, self.mode, self.max_rounds = model, parse_json, mode, max_rounds
        self.protocol = protocol
        if protocol not in ("legacy","strict_json_v2") or (protocol!="legacy" and mode!="agent"):
            raise ValueError("Unknown or inapplicable tool protocol")
        if protocol=="strict_json_v2": model.system_instruction=STRICT_SYSTEM
        self.metadata = {**model.metadata, "tool_mode": mode, "maximum_model_rounds": max_rounds,
            "available_tools": ["get_atom", "measure_distance"], "tool_visibility": "supplied coordinates only; no label/filesystem/network access"}
        if protocol!="legacy":
            self.metadata.update(tool_protocol=protocol, adapter_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                system_instruction_sha256=hashlib.sha256(STRICT_SYSTEM.encode()).hexdigest(),
                format_failures_consume_model_rounds=True, selection_status="post-hoc interface repair diagnostic, not preregistered")

    def __call__(self, prompt):
        payload = parse_payload(prompt)
        if payload.get("task") != "ca_contact" or "coordinates" not in payload:
            raise ValueError("Tool comparison supports the single coordinate track only")
        usage = {"input_tokens": 0, "output_tokens": 0, "gpu_peak_allocated_bytes": 0, "tool_trace": [], "model_calls": 0}
        if self.protocol!="legacy": usage["model_trace"]=[]
        if self.mode == "fixed":
            args = {"atom_pair": payload["query_atoms"]}
            result = execute_tool(payload, "measure_distance", args)
            usage["tool_trace"].append({"tool": "measure_distance", "arguments": args, "result": result})
            facts = {k:v for k,v in payload.items() if k != "coordinates"}
            facts["distance_fact"] = result
            call_prompt = SINGLE_INSTRUCTION + json.dumps(facts, separators=(",", ":"))
        else:
            call_prompt = ("You may use geometry tools before answering. Return either a final answer JSON as requested below, "
                "or {\"action\":\"call_tool\",\"tool\":\"measure_distance\",\"arguments\":{\"atom_pair\":[two atom identifiers]}} "
                "or {\"action\":\"call_tool\",\"tool\":\"get_atom\",\"arguments\":{\"atom\":one atom identifier}}. "
                "Only supplied atoms are accessible. Do not invent tool outputs. Maximum three model calls.\n" + prompt)
        for index in range(1 if self.mode == "fixed" else self.max_rounds):
            try:
                raw, info = self.model(call_prompt)
            except Exception as error:
                raise ToolBackendError(str(error),usage) from error
            usage["model_calls"] += 1
            for field in ("input_tokens", "output_tokens"): usage[field] += info.get(field, 0)
            usage["gpu_peak_allocated_bytes"] = max(usage["gpu_peak_allocated_bytes"], info.get("gpu_peak_allocated_bytes", 0))
            if self.protocol!="legacy":
                usage["model_trace"].append({"round":index+1,"prompt_sha256":hashlib.sha256(call_prompt.encode()).hexdigest(),
                    "raw_response":raw,"usage":info})
            try:
                output = self.parse_json(raw)
            except Exception as error:
                usage["tool_calls"]=len(usage["tool_trace"])
                if self.protocol!="legacy" and index+1<self.max_rounds:
                    usage["model_trace"][-1]["protocol_error"]=str(error)
                    call_prompt += "\nProtocol error: your last reply was not one valid JSON object. Return ONLY one tool-request object or the final answer object. No prose or imagined tool results."
                    continue
                raise ToolBackendError(str(error),usage,raw) from error
            if output.get("action") != "call_tool":
                usage["tool_calls"] = len(usage["tool_trace"])
                return raw, usage
            if self.mode != "agent": raise ToolBackendError("Unexpected tool request in fixed workflow",usage,raw)
            if index + 1 == self.max_rounds:
                usage["tool_calls"]=len(usage["tool_trace"])
                raise ToolBackendError("Tool agent model-call budget exhausted without final answer",usage,raw)
            try:
                result = execute_tool(payload, output.get("tool"), output.get("arguments"))
            except ValueError as error:
                result = {"error": str(error)}
            event = {"tool": output.get("tool"), "arguments": output.get("arguments"), "result": result}
            usage["tool_trace"].append(event)
            call_prompt += "\nAssistant tool request:\n" + raw + "\nVerified tool result:\n" + json.dumps(event) + "\nNow return a final answer JSON or another permitted tool request."
        raise ValueError("No final answer")
