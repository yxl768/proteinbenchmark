"""Cache small official DPLM sources at one resolved commit for adapter auditing."""
from .io import ROOT,fetch,load,dump,sha256,stamp

def main():
    root=ROOT/'resources/dplm_source'; lock=root/'source.lock.json'
    if lock.exists(): raise SystemExit('Source audit cache is immutable')
    commit_path=fetch('https://api.github.com/repos/bytedance/dplm/commits/main',root/'upstream_commit.json')
    commit=load(commit_path)['sha']
    tree=load(fetch(f'https://api.github.com/repos/bytedance/dplm/git/trees/{commit}?recursive=1',root/'tree.json'))
    names=['src/byprot/models/dplm2/modules/dplm2_modeling_esm.py','src/byprot/models/utils.py',
           'src/byprot/models/dplm2/dplm2.py','src/byprot/datamodules/dataset/tokenized_protein.py']
    names.extend(row['path'] for row in tree['tree'] if row['type']=='blob' and row['path'].startswith('src/byprot/models/structok/') and row['path'].endswith('.py'))
    for name in sorted(set(names)):
        fetch(f'https://raw.githubusercontent.com/bytedance/dplm/{commit}/{name}',root/name)
    meta=fetch('https://huggingface.co/api/models/airkingbd/struct_tokenizer?blobs=true',root/'struct_tokenizer_manifest.json')
    data=load(meta)
    for row in data['siblings']:
        if row['rfilename'].endswith('.yaml'):
            fetch(f"https://huggingface.co/airkingbd/struct_tokenizer/resolve/{data['sha']}/{row['rfilename']}",root/'struct_tokenizer'/row['rfilename'])
    dump(lock,{'created_at_utc':stamp(),'commit':commit,'files':{name:sha256(root/name) for name in sorted(set(names))},
        'struct_tokenizer_revision':data['sha'],'struct_tokenizer_manifest_sha256':sha256(meta)})
    print('Pinned DPLM',commit,'source files',len(names),'tokenizer files',[(r['rfilename'],r.get('size')) for r in data['siblings']])

if __name__=='__main__': main()
