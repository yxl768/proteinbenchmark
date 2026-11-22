"""Check whether an outer Markdown JSON fence alone changes the gate QA grade."""
import re
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.score_remaining_qa_20261113 import score_row

NAME='tocopherol_gate_qa_20261121'
EXP,OUT=(ROOT/p/NAME for p in ('experiments','review'))


def run():
    receipt=load(OUT/'latest_verified.json')
    assert receipt['complete'] and sha256(OUT/'scores.jsonl')==receipt['scored_rows_sha256']
    requests={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')}
    truth={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    output=[]
    fence=re.compile(r'`{3}(?:json)?[ \t]*\r?\n(.+?)\r?\n`{3}',re.DOTALL|re.IGNORECASE)
    for raw in read_jsonl(OUT/'scores.jsonl'):
        rid=raw['request_id'];text=raw['raw_response'];wrapped=fence.fullmatch(text.strip())
        def grade(value):
            return score_row(requests[rid],truth[rid],{'raw_response':value,'output_tokens':raw['output_tokens']})['complete_answer_correct']
        strict=grade(text)
        assert strict==raw['complete_answer_correct']
        robust=grade(wrapped.group(1)) if wrapped else strict
        output.append(dict(request_id=rid,model=raw['arm'],condition=raw['condition'],single_outer_fence=bool(wrapped),
                           original_complete=strict,outer_fence_removed_complete=robust))
    assert len(output)==23 and len(set(r['request_id'] for r in output))==23
    write_jsonl(OUT/'outer_fence_audit.jsonl',output)
    result=dict(post_hoc=True,primary_scores_sha256=receipt['scored_rows_sha256'],number_fenced=sum(r['single_outer_fence'] for r in output),
                newly_passing=[(r['model'],r['condition']) for r in output if not r['original_complete'] and r['outer_fence_removed_complete']],
                sensitivity_scores_sha256=sha256(OUT/'outer_fence_audit.jsonl'))
    dump(OUT/'outer_fence_summary.json',result)
    print('GATE_FENCE_SENSITIVITY',result,flush=True)


if __name__=='__main__':
    run()
