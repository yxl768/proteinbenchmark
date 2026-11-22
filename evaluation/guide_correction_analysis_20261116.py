"""Apply the same descriptive statistics to the separately frozen512-token cohort."""
import argparse
from datetime import datetime
import json
from zipfile import ZipFile
from zoneinfo import ZoneInfo
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation import guide_completion_audit_20261116 as audit
from evaluation import guide_extended_metrics_20261116 as extended

OUT=ROOT/'review/guide_completion_20261116'
OLD='aperture_distance_20261116';NEW='aperture512_20261116'


def declare():
    path=OUT/'correction_analysis_protocol.json'
    if path.exists():
        assert load(path)['script_sha256']==sha256(__file__)
        return
    freeze(path,dict(declared_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        scope='Separate72-request512-token correction. No output selection or scientific-score change. Same numerical/control and exploratory classification diagnostics as original cohorts.',
        original_analysis_sha256=sha256(audit.__file__),original_extended_metrics_sha256=sha256(extended.__file__),
        comparison='Report paired256/512 strict-schema and full-correct changes for every condition; retain all72. Token-prefix agreement is descriptive, not an assertion or admission filter.',
        script_sha256=sha256(__file__)))


def main():
    declare();audit.outputs()
    audit.PACKETS=['native_completion_20261116',NEW]
    audit.OUT=OUT/'budget512_analysis';audit.outputs()
    extended.PACKETS=['native_completion_20261116',OLD,NEW];extended.main()
    receipt=load(OUT/'received_complete/transfer_receipt.json')
    assert sha256(receipt['saved_path'])==receipt['remote_sha256']
    scored={p:{r['request_id']:r for r in read_jsonl(ROOT/'review'/p/'scored/per_request.jsonl')} for p in [OLD,NEW]}
    with ZipFile(receipt['saved_path']) as z:
        raw={p:{r['request_id']:r for name in z.namelist() if name.startswith(p+'/results/') and '/responses/' in name and name.endswith('.json') for r in [json.loads(z.read(name))]} for p in [OLD,NEW]}
    assert raw[OLD].keys()==raw[NEW].keys()==scored[OLD].keys()==scored[NEW].keys() and len(raw[NEW])==72
    rows=[]
    for rid,a in raw[OLD].items():
        b=raw[NEW][rid];sa=scored[OLD][rid];sb=scored[NEW][rid]
        assert a['input_ids_sha256']==b['input_ids_sha256'] and a['prompt_sha256']==b['prompt_sha256']
        rows.append(dict(request_id=rid,condition=a['condition'],old_tokens=a['output_tokens'],new_tokens=b['output_tokens'],
                         old_at_cap=a['output_tokens']==256,new_at_cap=b['output_tokens']==512,
                         prefix_matches=a['output_ids']==b['output_ids'][:len(a['output_ids'])],
                         old_schema=sa['schema_valid'],new_schema=sb['schema_valid'],old_complete=sa['complete_answer_correct'],new_complete=sb['complete_answer_correct']))
    conditions=[]
    for c in sorted({r['condition'] for r in rows}):
        rr=[r for r in rows if r['condition']==c]
        conditions.append(dict(condition=c,n=len(rr),**{k:sum(r[k] for r in rr) for k in ['old_at_cap','new_at_cap','prefix_matches','old_schema','new_schema','old_complete','new_complete']}))
    dump(OUT/'budget_comparison.json',dict(archive_sha256=receipt['remote_sha256'],all72_inputs_identical=True,
        original_batches_preserved=load(ROOT/'review'/NEW/'scored/summary.json')['original_batches_preserved'],
        conditions=conditions,rows=rows,notes='A same-input budget correction, not72 new questions or independent families. Do not pool the cohorts.',script_sha256=sha256(__file__)))
    print('CORRECTION_ANALYSIS_COMPLETE',conditions)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--declare',action='store_true');a=p.parse_args()
    declare() if a.declare else main()
