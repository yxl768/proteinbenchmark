"""Audit valid-answer token budgets independently of actual model responses."""
from datetime import datetime
import json
from zoneinfo import ZoneInfo
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.score_native_completion_20261116 import strict_score


def main():
    records={}
    paths={'aperture_distance_20261116':'resources/qwen35_27b_20261027/tokenizer.json',
           'native_completion_20261116':'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'}
    assert sha256(ROOT/paths['aperture_distance_20261116'])==load(ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json')['files']['tokenizer.json']['sha256']
    native_manifest=load(ROOT/'experiments/evolllama_native_20261115/model_manifest.json')
    assert sha256(ROOT/paths['native_completion_20261116'])==next(x['sha256'] for x in native_manifest['files'] if x['path']=='llm/tokenizer.json')
    for packet,relative in paths.items():
        tok=Tokenizer.from_file(str(ROOT/relative));exp=ROOT/'experiments'/packet
        reqs={r['request_id']:r for r in read_jsonl(exp/'requests.jsonl')};rows=[]
        for t in read_jsonl(exp/'targets_private.jsonl'):
            a={}
            for s in ([t['side']] if t['side'] else ['A','B']):
                suf='' if t['side'] else '_'+s
                absent=t['condition']=='sequence' or (t['condition']=='missing' and s=='B')
                if t['task']!='gate':a['answer'+suf]='insufficient_evidence' if absent else t['states'][s]['answer']
                a['distance'+suf]=None if absent else t['states'][s]['distance']
                a['witness'+suf]=None if absent else t['states'][s]['witness']
            if not t['side']:a['change']='insufficient_evidence' if t['insufficient'] else t['change']
            rounded={k:(round(v) if k.startswith('distance') and v is not None else v) for k,v in a.items()}
            variants={'full_precision_spaced':json.dumps(a),'full_precision_compact':json.dumps(a,separators=(',',':')),
                      'integer_distance_compact':json.dumps(rounded,separators=(',',':'))}
            fn=score_row if t['task']=='gate' else strict_score
            lengths={}
            for name,answer in variants.items():
                assert fn(reqs[t['request_id']],t,dict(raw_response=answer,output_tokens=1))['complete_answer_correct']
                lengths[name]=len(tok.encode(answer,add_special_tokens=False).ids)
            rows.append(dict(request_id=t['request_id'],condition=t['condition'],tokens=lengths))
        summary={v:dict(max_tokens=max(r['tokens'][v] for r in rows),over_256_with_EOS=sum(r['tokens'][v]+1>256 for r in rows),over_512_with_EOS=sum(r['tokens'][v]+1>512 for r in rows)) for v in variants}
        records[packet]=dict(requests=len(rows),tokenizer_sha256=sha256(ROOT/relative),summary=summary,rows=rows)
    dump(ROOT/'review/guide_completion_20261116/answer_budget_audit.json',dict(audited_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        scope='Valid oracle feasibility, not model generations and not a proof of the shortest possible serialization. EOS reserves one token.',
        model_outputs_used=False,scientific_thresholds_changed=False,records=records,script_sha256=sha256(__file__)))
    print({k:v['summary'] for k,v in records.items()})


if __name__=='__main__':main()
