"""Match the browser-delivered bytes to the remote size and SHA, then score them."""
import argparse
from pathlib import Path
import re
from shutil import copyfile
from zipfile import ZipFile
from conformation_grounding.io import ROOT,load,sha256
from evaluation.score_remaining_units_20261120 import OUT,score


def receive(name,size,digest):
    assert re.fullmatch(r'remaining_experiments_\d{8}_\d{6}\.zip',name)
    assert re.fullmatch('[a-f0-9]{64}',digest) and size>0
    folder=OUT/'received';folder.mkdir(exist_ok=True,parents=True)
    target=folder/name
    if not target.is_file():
        downloads=Path.home()/'Downloads'
        choices=[p for p in downloads.iterdir() if p.is_file() and p.stat().st_size==size and (p.suffix=='.crdownload' or p.name.startswith(name[:-4]))]
        source=next(p for p in choices if sha256(p)==digest)
        temp=target.with_suffix('.part')
        copyfile(source,temp)
        assert temp.stat().st_size==size and sha256(temp)==digest
        with ZipFile(temp) as incoming:
            assert 'status.json' in incoming.namelist() and incoming.testzip() is None
        temp.replace(target)
    assert target.stat().st_size==size and sha256(target)==digest
    earlier=sorted(p for p in folder.glob('remaining_experiments_*.zip')
                   if p.name<name and (OUT/'scored'/p.stem/'summary.json').is_file())
    if earlier:
        assert sha256(earlier[-1])==load(OUT/'scored'/earlier[-1].stem/'summary.json')['sha256']
        with ZipFile(earlier[-1]) as old,ZipFile(target) as new:
            for item in old.namelist():
                if '/responses/' in item or item.endswith('/adapter.pt'):
                    assert old.read(item)==new.read(item),item
    score(target,digest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('bytes',type=int);p.add_argument('digest')
    a=p.parse_args();receive(a.name,a.bytes,a.digest)
