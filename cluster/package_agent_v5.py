from zipfile import ZIP_DEFLATED,ZipFile
from conformation_grounding.io import ROOT,dump,sha256

path=ROOT/'deliverables/agent_protocol_v5.zip'
if path.exists(): raise SystemExit('Refuse to overwrite an existing deployment archive')
files=sorted((ROOT/'conformation_grounding').glob('*.py'))
with ZipFile(path,'w',ZIP_DEFLATED) as z:
    for item in files:z.write(item,item.relative_to(ROOT).as_posix())
with ZipFile(path) as z:
    if z.testzip():raise SystemExit('Bad archive')
dump(path.with_suffix('.manifest.json'),{'sha256':sha256(path),'files':{p.relative_to(ROOT).as_posix():sha256(p) for p in files},
    'excludes':'all experiment inputs/labels/results/checkpoints; only our Python source'})
print(path,sha256(path),path.stat().st_size)
