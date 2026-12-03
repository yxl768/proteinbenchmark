"""Extract the original contact structures from the frozen submission ZIP."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    index = json.loads(Path(__file__).with_name("raw_index.json").read_text(encoding="utf-8"))
    output = args.output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("choose an output directory outside the delivery")
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        members = {entry.filename.rsplit("data/structures/", 1)[-1]: entry
                   for entry in archive.infolist() if "data/structures/" in entry.filename}
        for name, expected in index.items():
            entry = members[name]
            if entry.file_size != expected["bytes"]:
                raise ValueError(f"Unexpected file size for {name}")
            destination = output / name
            if destination.is_file() and digest(destination) == expected["sha256"]:
                continue
            with NamedTemporaryFile(dir=output, delete=False) as temp, archive.open(entry) as source:
                temp_path = Path(temp.name)
                shutil.copyfileobj(source, temp)
            try:
                if digest(temp_path) != expected["sha256"]:
                    raise ValueError(f"Unexpected checksum for {name}")
                temp_path.replace(destination)
            finally:
                temp_path.unlink(missing_ok=True)
    print(f"Verified {len(index)} raw structures in {output}")


def digest(path):
    with path.open("rb") as stream:
        hash_value = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hash_value.update(chunk)
        return hash_value.hexdigest()


if __name__ == "__main__":
    main()
