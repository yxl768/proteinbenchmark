"""Re-score the frozen main contact cohort by original PDB first-release dates."""
from collections import defaultdict
from datetime import date

import gemmi
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import md_reaudit_statistics_20261114 as original
from evaluation.pocket_family_blind_20261115 import freeze


NAME='contact_release_dates_20261121'
EXP,OUT=(ROOT/p/NAME for p in ('experiments','review'))
BINS=('before_2015','2015_to_2019','2020_to_2023','2024_onwards')


def run():
    original_scores=original.OUT/'uncertainty/pair_results_private.jsonl'
    receipt=original.OUT/'uncertainty/summary.json'; scores=read_jsonl(original_scores)
    ids={r['pair_id'] for r in scores}; roots={i.split('::')[0] for i in ids}
    files=[ROOT/r/'data_manifest/pilot_manifest.jsonl' for r in sorted(roots)];checkpoint=original.NINE/'completion.json'
    freeze(EXP/'protocol.json',dict(inputs_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files+[original_scores,receipt,checkpoint]},
        code_sha256=sha256(__file__), grouping='Earliest PDB revision date for each of the two archived raw mmCIFs. Pair first jointly available on the later of those two dates. Fixed calendar epochs before 2015, 2015-2019, 2020-2023 and 2024 onwards. Also count pairs with both or only one structure first available in 2024 onwards. Report all 2006 questions including invalid/no-answer outputs, pooled counts plus equal group means after averaging within pair and 5000 family bootstrap draws. Post hoc release-date diagnostic. Calendar boundaries do not represent a known model training cutoff.'))
    assert sha256(original.NINE/'responses.jsonl')==load(checkpoint)['responses_sha256']
    assert len(ids)==223 and len(scores)==2006 and len({r['question_id'] for r in scores})==2006
    by_pair={};date_cache={};hashes={}
    for source in files:
        base=source.parent.parent
        for r in read_jsonl(source):
            pid=base.relative_to(ROOT).as_posix()+'::'+r['pair_id']
            if pid not in ids:continue
            dates=[];pdb=[]
            for side in ('A','B'):
                path=base/r['raw_'+side];key=r['raw_sha256_'+side]
                assert sha256(path)==key
                if key not in date_cache:
                    block=gemmi.cif.read(str(path)).sole_block()
                    revisions=[date.fromisoformat(d) for d in block.find_values('_pdbx_audit_revision_history.revision_date') if d not in ('?','.')]
                    assert revisions
                    date_cache[key]=min(revisions).isoformat()
                released=date_cache[key];assert released==min(r['metadata_'+side]['release_date'])
                dates.append(released);pdb.append(path.stem.upper());hashes[path.relative_to(ROOT).as_posix()]=key
            year=int(max(dates)[:4]);k=0 if year<2015 else 1 if year<2020 else 2 if year<2024 else 3
            assert pid not in by_pair
            by_pair[pid]=dict(pair_id=pid,PDB=pdb,release_dates=dates,pair_available=max(dates),epoch=BINS[k],both_2024_onwards=min(dates)>='2024-01-01')
    assert ids==set(by_pair)
    # Use the main experiment's original raw response, truth calculation and scoring functions.
    rows=read_jsonl(original.REP/'evaluation_rows_private.jsonl');targets={r['request_id']:r for r in read_jsonl(original.PLAN/'contact_targets_evaluator_only.jsonl')}
    responses={r['request_id']:r for r in read_jsonl(original.NINE/'responses.jsonl')}; paired=defaultdict(list)
    for r in rows:
        rid=r['request_id']
        if rid not in responses:continue
        assert responses[rid]['prompt_sha256']==targets[rid]['prompt_sha256']==r['prompt_sha256']
        pred=None if responses[rid].get('error') else original.extract_json(responses[rid]['raw_response'])
        assert pred==responses[rid]['prediction']; graded=original.score(pred,targets[rid],.5)
        paired[r['question_id']].append((graded['correct'],graded['evidence_correct']))
    assert set(paired)=={r['question_id'] for r in scores} and all(len(x)==2 for x in paired.values())
    for r in scores:
        a,b=paired[r['question_id']];assert (a[0] and b[0])==r['correct'] and (a[1] and b[1])==r['evidence_correct']
    assert sum(r['correct'] for r in scores)==659 and sum(r['evidence_correct'] for r in scores)==13
    def describe(rows):
        return dict(pairs=len({r['pair_id'] for r in rows}),questions=len(rows),groups=len({r['block_id'] for r in rows}),
            correct=sum(r['correct'] for r in rows),evidence_complete=sum(r['evidence_correct'] for r in rows),
            paired_classification=original.describe(rows,'correct'),paired_evidence=original.describe(rows,'evidence_correct'),
            changed_questions=sum(r['contact_changed'] for r in rows),changed_correct=sum(r['correct'] and r['contact_changed'] for r in rows))
    summary={k:describe([r for r in scores if by_pair[r['pair_id']]['epoch']==k]) for k in BINS}
    summary['both_2024_onwards']=describe([r for r in scores if by_pair[r['pair_id']]['both_2024_onwards']])
    assert sum(summary[k]['questions'] for k in BINS)==2006
    write_jsonl(OUT/'pair_release_dates.jsonl',[by_pair[k] for k in sorted(by_pair)])
    dump(OUT/'summary.json',dict(epochs=summary,overall=describe(scores),raw_coordinate_files_sha256=hashes,
        registered_protocol_sha256=sha256(EXP/'protocol.json'),release_rows_sha256=sha256(OUT/'pair_release_dates.jsonl')))
    print('DATED',[(k,summary[k]['pairs'],summary[k]['correct'],summary[k]['questions']) for k in summary])


if __name__=='__main__':run()
