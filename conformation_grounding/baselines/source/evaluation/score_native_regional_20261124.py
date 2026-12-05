"""Score every original EvoLlama answer against private, coordinate-verified regional count targets."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import compositional_audit_20261114 as original
from evaluation.native_regional_packet_20261124 import CONDITIONS,EXP,OUT
from evaluation.pocket_family_blind_20261115 import freeze


def protocol():
    freeze(OUT/'score_protocol.json',dict(private_targets=sha256(EXP/'targets_private.jsonl'),requests=sha256(EXP/'requests.jsonl'),
        inherited_strict_scoring=sha256(original.__file__),model_protocol=sha256(EXP/'protocol.json'),code=sha256(__file__),
        primary_condition='paired',denominators='All raw responses in each original condition. Unparseable and schema-invalid responses are incorrect. Same one native partner system, no family-population interval.'))


def score(path,expected):
    protocol()
    assert len(expected)==64 and sha256(path)==expected
    req={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')};gold={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    assert gold.keys()==req.keys()
    for target in gold.values():assert original.assess(target['expected'],target['expected'],'interface_count')['complete_correct']
    tokenizer=Tokenizer.from_file(str(ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'))
    h=lambda v:hashlib.sha256(v).hexdigest()
    with ZipFile(path) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
        assert z.read('packet.lock.json')==(EXP/'packet.lock.json').read_bytes()
        sub=json.loads(z.read('submitted.json'));jobs={s['unit']:s['job'] for s in sub.values()}
        assert set(jobs)=={str(q['shard']) for q in req.values()}
        audit={};results=[]
        for unit,job in jobs.items():
            path0='results/'+unit+'/'
            runtime=json.loads(z.read(path0+'runtime.json'));check=json.loads(z.read(path0+'input_audit.json'));end=json.loads(z.read(path0+'completion.json'))
            assert runtime['job']==job==end['job'] and runtime['protocol']==sha256(EXP/'protocol.json') and runtime['audit']==h(z.read(path0+'input_audit.json'))
            assert runtime['model_manifest']==sha256(ROOT/'experiments/evolllama_native_20261115/model_manifest.json') and runtime['greedy'] and runtime['dtype']=='float32'
            assert check['passed'] and check['native_A']!=check['native_B'] and max(check['control_max_errors'].values())<=.002
            assert all(s['observed']==s['positions']==201 and len(s['chains'])==2 and s['cross_chain_edges']>0 for s in check['states'].values())
            expected_ids={k for k,q in req.items() if str(q['shard'])==unit}
            paths={Path(n).stem:n for n in z.namelist() if n.startswith(path0+'responses/') and n.endswith('.json')}
            assert paths.keys()==expected_ids and end['responses']==len(expected_ids)
            audit[unit]=dict(job=job,native_full_positions=201,control_errors=check['control_max_errors'],minimum_cross_chain_edges=min(s['cross_chain_edges'] for s in check['states'].values()))
            for key in sorted(paths):
                raw=json.loads(z.read(paths[key]));q=req[key];target=gold[key]
                assert raw['request_id']==key and raw['condition']==q['condition'] and raw['prompt_sha256']==q['prompt_sha256']==h(q['prompt'].encode())
                assert raw['native_blocks']==len(q['pdb_files']) and raw['output_tokens']==len(raw['output_ids']) and raw['output_tokens']>0
                assert tokenizer.decode(raw['output_ids'],skip_special_tokens=True)==raw['raw_response']
                try:pred=original.strict_object(raw['raw_response']);parsed=True
                except (TypeError,ValueError):pred=None;parsed=False
                flags=original.assess(pred,target['expected'],'interface_count')
                results.append(dict(request_id=key,question_id=q['question_id'],condition=q['condition'],job=job,strict_json_parse=parsed,expected=target['expected'],parsed=pred,**flags))
    assert len(results)==len(req)==len({r['request_id'] for r in results})
    by={}
    for c in CONDITIONS:
        part=[r for r in results if r['condition']==c];by[c]=dict(n=len(part),**{k:sum(r[k] for r in part) for k in ('strict_json_parse','schema_valid','labels_correct','evidence_correct','complete_correct')})
    write_jsonl(OUT/'scored_responses.jsonl',results)
    summary=dict(complete=True,archive=path.name,archive_sha256=expected,bytes=path.stat().st_size,jobs=jobs,responses=len(req),questions=len({q['question_id'] for q in req.values()}),
        independent_native_partner_systems=1,by_condition=by,scored_sha256=sha256(OUT/'scored_responses.jsonl'),input_audits=audit,
        correct_all_conditions=sum(r['complete_correct'] for r in results),primary=by['paired'],score_protocol_sha256=sha256(OUT/'score_protocol.json'))
    dump(OUT/'scored_summary.json',summary);print('NATIVE_MODEL_SCORED',summary['responses'],by,flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:protocol()
    else:score(Path(sys.argv[1]),sys.argv[2])
