"""Download only small upstream manifests, not complete structure archives."""
from .io import ROOT, dump, fetch, fetch_json, load


def main():
    directory = ROOT / "data_manifest" / "upstream"
    lock_path = directory / "sources.lock.json"
    if lock_path.exists():
        lock = load(lock_path)
    else:
        commit = fetch_json("https://api.github.com/repos/seoklab/promise-bench/commits/main")["sha"]
        listing = fetch_json("https://api.osf.io/v2/nodes/pz4a9/files/osfstorage/66c328c438497880962d3034/")
        record = next(item for item in listing["data"] if item["attributes"]["name"] == "dataset.json")
        lock = {"promise_commit": commit, "cryptobench_url": record["links"]["download"],
                "cryptobench_sha256": record["attributes"]["extra"]["hashes"]["sha256"],
                "cryptobench_file_id": record["id"]}
        dump(lock_path, lock)
    for name in ("intrinsic.csv", "ligand-induced.csv", "protein-induced.csv"):
        url = f"https://raw.githubusercontent.com/seoklab/promise-bench/{lock['promise_commit']}/data/dataset/{name}"
        fetch(url, directory / ("promise_" + name))
        print("Downloaded", name, flush=True)
    fetch(lock["cryptobench_url"], directory / "cryptobench.json", lock["cryptobench_sha256"])
    crypto = load(directory / "cryptobench.json")
    first = next(iter(crypto))
    print("CryptoBench apo entries:", len(crypto), "example:", first, crypto[first][0], flush=True)


if __name__ == "__main__":
    main()
