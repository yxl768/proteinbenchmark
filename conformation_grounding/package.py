"""Package the self-contained offline inference/evaluation pilot for cluster upload."""
import argparse
from zipfile import ZIP_DEFLATED, ZipFile

from .io import ROOT, dump, sha256, stamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", default="pilot_cluster_bundle.zip")
    args = parser.parse_args()
    if "/" in args.filename or "\\" in args.filename or not args.filename.endswith(".zip"):
        parser.error("--filename must be a simple .zip filename")
    files = []
    for directory in ("conformation_grounding", "configs", "cluster", "tests", "questions", "labels_private", "mapping", "experiments", "model_inputs"):
        files.extend(path for path in (ROOT / directory).rglob("*") if path.is_file()
                     and "__pycache__" not in path.parts)
    files.extend((ROOT / "structures" / "normalized").glob("*.json"))
    files.extend(path for path in (ROOT / "data_manifest").glob("*") if path.is_file())
    files.extend(path for path in (ROOT / "data_manifest" / "upstream").glob("*") if path.is_file())
    files.extend(path for path in (ROOT / "runs" / "pilot_v1").glob("*") if path.is_file())
    for name in ("geometry", "constant_contact", "constant_no_contact"):
        files.extend(path for path in (ROOT / "runs" / "pilot_v1" / name).glob("*") if path.is_file())
    files.extend(ROOT / name for name in ("README.md", "requirements.txt", "requirements.lock.txt"))
    output = ROOT / "deliverables" / args.filename
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, str(path.relative_to(ROOT)))
    with ZipFile(output, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError("Archive integrity error: " + bad)
    dump(output.with_suffix(".manifest.json"), {"created_at_utc": stamp(), "sha256": sha256(output),
        "bytes": output.stat().st_size, "files": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in sorted(set(files))},
        "excluded": [".venv", "original mmCIF caches", "authentication credentials"]})
    print(f"Packaged {len(set(files))} files; {output.stat().st_size / 1024 ** 2:.2f} MiB:", output)


if __name__ == "__main__":
    main()
