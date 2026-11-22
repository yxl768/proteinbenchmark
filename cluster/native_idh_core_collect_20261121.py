"""Package public protocol, generation-time checks and individually auditable predictions."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import time

from dispatch import ROOT, sha, verify

if __name__=='__main__':
    verify()
    out=Path.home()/('native_idh_core_results_'+time.strftime('%Y%m%d_%H%M%S')+'.zip')
    with ZipFile(out,'x',ZIP_DEFLATED) as archive:
        for name in ('submitted.json','protocol.json','packet.lock.json'):
            archive.write(ROOT/name,name)
        for p in sorted((ROOT/'results').rglob('*.json')):
            archive.write(p,p.relative_to(ROOT).as_posix())
    print('RESULTS',out.name,out.stat().st_size,sha(out),flush=True)
