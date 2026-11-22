"""Pinned public component downloads, streaming and SHA checked; no paid APIs."""
from __future__ import annotations
import argparse
import hashlib
import shutil
import urllib.request
from .io import ROOT,dump,load,sha256,stamp,fetch

def stream_download(url,path,size,digest):
    if path.exists():
        if path.stat().st_size!=size or sha256(path)!=digest: raise ValueError('Existing component differs; not replacing')
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(path.parent).free < 3*size: raise ValueError('Insufficient temporary disk budget')
    temporary=path.with_suffix(path.suffix+'.download.part')
    if temporary.exists(): raise ValueError('Partial download exists; preserve it and investigate before retry')
    request=urllib.request.Request(url,headers={'User-Agent':'ConformationGroundingDevelopment/0.2'})
    checksum=hashlib.sha256(); count=0
    with urllib.request.urlopen(request,timeout=45) as response,temporary.open('xb') as out:
        while True:
            block=response.read(4*1024**2)
            if not block: break
            count+=len(block)
            if count>size: raise ValueError('Source exceeds expected size')
            checksum.update(block); out.write(block)
            if count//(64*1024**2)!=(count-len(block))//(64*1024**2): print(path.name,count,'/',size,flush=True)
    if count!=size or checksum.hexdigest()!=digest: raise ValueError('Source byte length/checksum mismatch')
    temporary.rename(path)
    dump(path.with_suffix(path.suffix+'.source.json'),{'url':url,'retrieved_at_utc':stamp(),'sha256':digest,'bytes':count})
    return path

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('component',choices=('esm_decoder','dplm2','dplm_tokenizer')); args=parser.parse_args()
    if args.component=='esm_decoder':
        manifest=load(ROOT/'resources/extension_discovery_20261008/biohub_esm3-sm-open-v1.json')
        name='data/weights/esm3_structure_decoder_v0.pth'; root=ROOT/'resources/esm3_decoder'
        selected=[f for f in manifest['siblings'] if f['rfilename']==name]
    elif args.component=='dplm2':
        manifest=load(ROOT/'resources/extension_discovery_20261008/airkingbd_dplm2_150m.json')
        root=ROOT/'resources/dplm2_150m'; selected=[f for f in manifest['siblings'] if f['rfilename'] not in ('.gitattributes','README.md')]
    else:
        manifest=load(ROOT/'resources/dplm_source/struct_tokenizer_manifest.json')
        root=ROOT/'resources/dplm_struct_tokenizer'; selected=[f for f in manifest['siblings'] if f['rfilename'] in ('config.yaml','dplm2_struct_tokenizer.ckpt')]
    records=[]
    for file in selected:
        name=file['rfilename']; url=f"https://huggingface.co/{manifest['id']}/resolve/{manifest['sha']}/{name}"
        path=root/name
        if file.get('lfs'):
            stream_download(url,path,file['size'],file['lfs']['sha256'])
        else:
            fetch(url,path)
            if path.stat().st_size!=file['size']: raise ValueError('Metadata source length mismatch')
        records.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha256(path),'bytes':path.stat().st_size})
    dump(root/'staging.json',{'created_at_utc':stamp(),'repo_id':manifest['id'],'revision':manifest['sha'],
        'component':args.component,'files':records,'inference_status':'not_run_at_staging','GPU_hours':0,
        'download_scope':'public fixed revisions only; no account, credentials or paid API; no security/network settings changed'})
    print(args.component,'staged',sum(r['bytes'] for r in records),flush=True)

if __name__=='__main__': main()
