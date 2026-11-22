"""Record exact local checkpoint file hashes without printing credentials."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
files = [path for path in args.checkpoint.rglob("*") if path.is_file()
         and path.suffix in (".json", ".safetensors", ".bin", ".model", ".txt", ".jinja")]
manifest = {}
for path in sorted(files):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    manifest[str(path.relative_to(args.checkpoint))] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"Hashed {len(manifest)} checkpoint files.")
