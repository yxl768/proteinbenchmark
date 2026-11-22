"""Launch public verifiers with original-workspace reads and network forbidden."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from .io import ROOT,dump,sha256,stamp

HARNESS=r'''
import json,os,pathlib,runpy,sys
bundle=pathlib.Path(sys.argv[1]).resolve()
out=pathlib.Path(sys.argv[2]).resolve()
which=sys.argv[3]
sys.dont_write_bytecode=True
sys.path.insert(0,str(bundle))
allowed=[bundle,out,pathlib.Path(sys.base_prefix).resolve(),pathlib.Path(sys.prefix).resolve()]
allowed_files={pathlib.Path(__file__).resolve()}
events={'denied_reads':0,'denied_network':0}
def guard(event,args):
    if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','urllib.Request'):
        events['denied_network']+=1
        raise PermissionError('Offline reproduction forbids network: '+event)
    if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        path=pathlib.Path(os.fsdecode(args[0])).resolve()
        if path not in allowed_files and not any(path.is_relative_to(base) for base in allowed):
            events['denied_reads']+=1
            raise PermissionError('Outside isolated artifact/dependencies: '+str(path))
sys.addaudithook(guard)
if which=='contact':
    from conformation_grounding.release_contact_verify import verify
    result=verify(bundle,out/'contact.json')
elif which=='tasks':
    sys.argv=[str(bundle/'tasks/recompute.py'),'--root',str(bundle/'tasks'),'--report',str(out/'tasks.json')]
    runpy.run_path(str(bundle/'tasks/recompute.py'),run_name='__main__')
elif which=='homology':
    sys.argv=[str(bundle/'homology/verify.py'),str(bundle/'homology')]
    runpy.run_path(str(bundle/'homology/verify.py'),run_name='__main__')
elif which=='index':
    from conformation_grounding.release_public_index import build
    build(bundle/'contact',bundle/'tasks',bundle/'homology',out/'reproduced_index')
    for name in ('evaluation_index.jsonl','pair_member_mapping.jsonl','source_fingerprints.json'):
        if (bundle/'evaluation'/name).read_bytes()!=(out/'reproduced_index'/name).read_bytes():
            raise ValueError('Recomputed public index differs: '+name)
    a=json.loads((bundle/'evaluation/coverage.json').read_text(encoding='utf8'))
    b=json.loads((out/'reproduced_index/coverage.json').read_text(encoding='utf8'))
    a.pop('created_at_utc',None);b.pop('created_at_utc',None)
    if a!=b:raise ValueError('Recomputed coverage differs')
else:raise ValueError(which)
(out/(which+'_guard.json')).write_text(json.dumps(events,indent=2)+'\n',encoding='utf8')
'''


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    bundle=a.bundle.resolve();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'review'):raise ValueError('Output must be review directory')
    if out.exists():raise ValueError('Use a new isolated verification output')
    out.mkdir(parents=True)
    before={f.relative_to(bundle).as_posix():sha256(f) for f in bundle.rglob('*') if f.is_file()}
    harness=out/'isolated_runner.py';harness.write_text(HARNESS,encoding='utf8')
    results=[]
    for name in ('contact','tasks','homology','index'):
        command=[sys.executable,'-I','-B',str(harness),str(bundle),str(out),name]
        with (out/(name+'.log')).open('w',encoding='utf8') as log:
            r=subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT)
        results.append({'name':name,'returncode':r.returncode,'command':command})
        print(name,r.returncode,flush=True)
    changed=[rel for rel,digest in before.items() if not (bundle/rel).is_file() or sha256(bundle/rel)!=digest]
    extra=[f.relative_to(bundle).as_posix() for f in bundle.rglob('*') if f.is_file() and f.relative_to(bundle).as_posix() not in before]
    record={'created_at_utc':stamp(),'passed':all(r['returncode']==0 for r in results) and not changed and not extra,
        'runs':results,'input_files_verified':len(before),'input_files_changed':changed,'extra_input_files':extra,
        'input_tree_sha256':hashlib.sha256(json.dumps(before,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        'outputs_sha256':{f.relative_to(out).as_posix():sha256(f) for f in sorted(out.rglob('*')) if f.is_file()},
        'verifier_harness_source_sha256':sha256(Path(__file__)),
        'original_workspace_reads_forbidden':True,'network_forbidden':True,'model_runs':0}
    dump(out/'summary.json',record)
    if not record['passed']:raise SystemExit(1)


if __name__=='__main__':main()
