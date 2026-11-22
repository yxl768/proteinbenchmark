from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fetch(url, path, expected_sha=None):
    """Cache immutable downloads; verify TLS and save provenance beside each file."""
    path = Path(path)
    metadata_path = path.with_suffix(path.suffix + ".source.json")
    if path.exists() and metadata_path.exists():
        metadata = load(metadata_path)
        if metadata["sha256"] != sha256(path):
            raise ValueError(f"Cache checksum mismatch: {path}")
        if metadata["url"] != url:
            raise ValueError(f"Refusing to replace a different cached source: {path}")
        if expected_sha and metadata["sha256"] != expected_sha:
            raise ValueError(f"Upstream checksum mismatch: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "ConformationGroundingPilot/0.1"})
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read()
                resolved_url = response.url
            digest = hashlib.sha256(body).hexdigest()
            if expected_sha and expected_sha != digest:
                raise ValueError(f"Upstream checksum mismatch: {url}")
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(body)
            temporary.replace(path)
            dump(metadata_path, {"url": url, "resolved_url": resolved_url,
                                 "retrieved_at_utc": stamp(), "sha256": digest, "bytes": len(body)})
            return path
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ConformationGroundingPilot/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)
