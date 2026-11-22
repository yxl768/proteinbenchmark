"""Small public metadata only; no weights, credentials, network settings or paid API calls."""
from .io import ROOT,fetch,load,dump,sha256,stamp

def main():
    output=ROOT/'resources/extension_discovery_20261008'
    if (output/'discovery.lock.json').exists(): raise SystemExit('Resource discovery is frozen')
    summaries=[]
    for repo in ('biohub/esm3-sm-open-v1','airkingbd/dplm2_150m','Qwen/Qwen3.5-27B'):
        name=repo.replace('/','_')
        path=fetch('https://huggingface.co/api/models/'+repo+'?blobs=true',output/(name+'.json'))
        data=load(path); files=data.get('siblings',[])
        summaries.append({'model_id':repo,'resolved_id':data.get('id'),'revision':data.get('sha'),
            'gated':data.get('gated'),'private':data.get('private'),'disabled':data.get('disabled'),
            'reported_file_bytes':sum(f.get('size',0) for f in files),
            'files':len(files),'metadata_sha256':sha256(path),'weights_downloaded':False})
    dump(output/'summary.json',{'created_at_utc':stamp(),'metadata_only':True,'models':summaries,
        'limits':'Repository listing does not prove local account access, complete dependency closure, approved license acceptance, VRAM fit, or inference success'})
    dump(output/'discovery.lock.json',{'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})
    print(summaries)

if __name__=='__main__': main()
