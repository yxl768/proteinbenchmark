"""Fetch only manifest-pinned public model files locally for authorized HPC upload."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import time

from cluster import evolllama_stage_20261115 as downloader

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'resources/native_multichain_20261115/evolllama/local_stage'


def main():
    manifest_path=ROOT/'experiments/evolllama_native_20261115/model_manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest()=='2bccb36f1bb6ad4f370b78cabfaa88f094e976db0eb3917f835208aade0533b1'
    manifest=json.loads(manifest_path.read_text());DEST.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(DEST).free>=30*1024**3
    downloader.ROOT=DEST
    start=time.time()
    downloader.save(DEST/'status.json',dict(status='downloading',started_epoch=start,total_bytes=sum(r['bytes'] for r in manifest['files'])))
    try:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:verified=list(pool.map(downloader.download,manifest['files']))
        downloader.save(DEST/'completion.json',dict(status='verified',files=verified,started_epoch=start,ended_epoch=time.time(),manifest_sha256=downloader.sha(manifest_path)))
    except BaseException as exc:
        downloader.save(DEST/'failure.json',dict(error=repr(exc),time=time.time()));raise


if __name__=='__main__':main()
