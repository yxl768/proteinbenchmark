"""Independent Biopython geometry audit and actual token-stream matching."""
import argparse,hashlib,json,math
from itertools import product
from pathlib import Path
from zipfile import ZipFile
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from transformers import AutoTokenizer
from conformation_grounding.io import ROOT,load,read_jsonl,dump,sha256
from evaluation.aperture_followup_tools_20261117 import AGENT_INSTRUCTION

OUT=ROOT/'review/followup_20261117'
def native():
    exp=ROOT/'experiments/native_extension_qa_20261117';truth={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')};cache={};records=[]
    for r in read_jsonl(exp/'requests.jsonl'):
        data=json.loads(r['prompt'].split('Data: ',1)[1]);target=truth[r['request_id']]
        for i,f in enumerate(r['pdb_files']):
            p=exp/f['path'];assert sha256(p)==f['sha256']
            if f['path'] not in cache:cache[f['path']]=PDBParser(QUIET=True).get_structure('audit',p)[0]
            st=cache[f['path']];block=data['structure_blocks_in_order'][i];groups=data['query_groups'][block['state']];coords={};sequence=''
            assert len(st)==r['chain_count']
            for alias,m in block['chain_map'].items():
                chain=st[m['pdb_chain']];residues=list(chain);assert len(residues)==m['residues']
                sequence+=''.join(seq1(x.resname) for x in residues)
                for residue in residues:
                    for a in ['N','CA','C','O']:
                        atom=residue[a];assert not atom.is_disordered() and abs(atom.occupancy-1)<1e-6
                    key=alias+':'+str(residue.id[1])+':CA'
                    if any(key in g for g in groups):coords[key]=[float(v) for v in residue['CA'].coord]
            assert sequence==r['sequences'][i] and 'X' not in sequence and len(sequence)==534
            distance=min(math.dist(coords[a],coords[b]) for a,b in product(*groups) if a.split(':')[0]!=b.split(':')[0])
            side=target['side'] or block['state'];error=abs(distance-target['states'][side]['distance']);assert error<1e-4
            records.append(dict(request_id=r['request_id'],state=side,pdb=f['path'],residues=len(sequence),chains=len(st),distance=distance,absolute_error=error))
    result=dict(passed=True,implementation='Biopython PDBParser + Python math.dist; independent of Gemmi packet construction.',structure_blocks=len(records),unique_structure_files=len(cache),max_distance_error=max(r['absolute_error'] for r in records),records=records,script_sha256=sha256(__file__))
    dump(OUT/'native_independent_input_audit.json',result);print({k:result[k] for k in ['passed','structure_blocks','unique_structure_files','max_distance_error']})
def tokens(archive,expected):
    assert sha256(archive)==expected
    exp=ROOT/'experiments/aperture_followup_20261117';reqs={r['request_id']:r for r in read_jsonl(exp/'requests.jsonl')}
    pre={r['request_id']:r for r in load(ROOT/'review/aperture_followup_20261117/preflight.json')['preflight']}
    tok=AutoTokenizer.from_pretrained(ROOT/'resources/qwen35_27b_20261027',local_files_only=True)
    def user(s):return dict(role='user',content=[dict(type='text',text=s)])
    checks=[]
    with ZipFile(archive) as z:
        for name in z.namelist():
            if not name.startswith(exp.name+'/results/') or '/responses/' not in name:continue
            r=json.loads(z.read(name));req=reqs[r['request_id']]
            if req['arm']=='qwen9b_agent':
                messages=[user(AGENT_INSTRUCTION+req['prompt'])]
                for i,g in enumerate(r['generations']):
                    ids=tok.apply_chat_template(messages,add_generation_prompt=True,enable_thinking=False)
                    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()==g['input_ids_sha256'] and len(ids)==g['input_tokens']
                    if i==0:assert g['input_ids_sha256']==pre[r['request_id']]['input_ids_sha256']
                    if i<len(r['tool_trace']):messages += [dict(role='assistant',content=g['raw_response']),user(json.dumps(dict(tool_result=r['tool_trace'][i]['result']),separators=(',',':')))]
                checks.append(dict(request_id=r['request_id'],matched_generation_inputs=len(r['generations'])))
            else:
                assert r['input_ids_sha256']==pre[r['request_id']]['input_ids_sha256'] and r['input_tokens']==pre[r['request_id']]['input_tokens']
                checks.append(dict(request_id=r['request_id'],matched_generation_inputs=1))
    dump(OUT/('token_audit_'+expected[:12]+'.json'),dict(passed=True,received_cases=len(checks),matched_generation_inputs=sum(r['matched_generation_inputs'] for r in checks),archive_sha256=expected,records=checks,script_sha256=sha256(__file__)))
    print('TOKEN_INPUTS_MATCHED',len(checks))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--sha256');a=p.parse_args();native()
    if a.archive:tokens(a.archive,a.sha256)
