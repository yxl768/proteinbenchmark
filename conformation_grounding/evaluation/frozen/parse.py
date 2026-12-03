import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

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
