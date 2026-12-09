"""Update the release's byte-level inventory after an intentional content change."""
from pathlib import Path
import hashlib
import json

BASE=Path(__file__).resolve().parents[1]

def main():
    target=BASE/'data_manifest/MANIFEST.json'
    files={}
    for p in sorted(BASE.rglob('*')):
        if not p.is_file() or p==target or '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo'):continue
        files[p.relative_to(BASE).as_posix()]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    target.write_text(json.dumps(dict(version='proteinbenchmark-20261210',date='2026-12-10',files=files),
        ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('Manifest files:',len(files))

if __name__=='__main__':main()
