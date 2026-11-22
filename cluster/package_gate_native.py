"""Offline native environment/input package; large verified weights transfer separately."""
import zipfile
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256

def main():
    path=ROOT/'deliverables/gating_native_offline_v1.zip'
    if path.exists(): raise SystemExit('Package exists; do not replace')
    files=list((ROOT/'conformation_grounding').glob('*.py'))
    files+=list((ROOT/'experiments/gating_native_dev_v1').glob('*.json*'))
    files+=list((ROOT/'resources/prot2chat/wheels_cp311_linux').glob('*.whl'))
    files+=[ROOT/'resources/prot2chat/upstream/prot2chat'/name for name in ('demo.py','preprocess.py','requirement.sh')]
    files+=[ROOT/'resources/prot2chat/hf_manifest.json']
    files+=[ROOT/'cluster/gating_native_env_setup.py']
    files += [ROOT/r['transport']['pdb_path'] for r in read_jsonl(ROOT/'experiments/gating_native_dev_v1/requests.jsonl') if r.get('transport')]
    files=sorted(set(files))
    inventory={f.relative_to(ROOT).as_posix():{'bytes':f.stat().st_size,'sha256':sha256(f)} for f in files}
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_STORED) as archive:
        for f in files:archive.write(f,f.relative_to(ROOT).as_posix())
    manifest={'sha256':sha256(path),'bytes':path.stat().st_size,'files':inventory,
              'scope':'Offline dependencies and 44 development native/sequence inputs only; no model execution, no checkpoint weights, no formal test'}
    dump(path.with_suffix('.manifest.json'),manifest)
    print(path,manifest['bytes'],manifest['sha256'])

if __name__=='__main__':main()
