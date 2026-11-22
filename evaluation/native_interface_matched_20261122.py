"""Within-system paired control audit for intact multichain sequence inputs."""
from collections import defaultdict

from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl


SYSTEMS=[
    ('IDH3','native_idh_seqres_20261122','choices.jsonl'),
    ('甘氨酸脱羧酶','native_glycine_assembly_20261122','requests.jsonl'),
    ('支链酮酸脱氢酶','native_branched_acid_20261122','requests.jsonl')]


def run():
    summary={};rows=[]
    for title,name,request_file in SYSTEMS:
        exp=ROOT/'experiments'/name;folder=ROOT/'review'/name
        if not (folder/'latest_verified.json').is_file():continue
        receipt=load(folder/'latest_verified.json');out=folder/'choice_scores.jsonl'
        assert receipt['complete'] and sha256(out)==(receipt.get('choice_scores_sha256') or receipt['scores'][out.name])
        assert sha256(ROOT/receipt['source_archive'])==receipt['archive_sha256']
        plan=load(exp/'protocol.json');requests=exp/request_file
        assert sha256(requests)==(plan.get('choices_sha256') or plan['requests'])
        prompts={r['request_id']:r for r in read_jsonl(requests) if r.get('options')}
        per=defaultdict(dict)
        for response in read_jsonl(out):
            key=(response['question_id'],response['permutation']);condition=response['condition']
            question=prompts[response['request_id']]
            assert key==(question['question_id'],question['permutation']) and condition==question['condition']
            assert condition not in per[key]
            per[key][condition]=(question,response)
        assert len(per)==18 and len({q for q,_ in per})==9
        measured=[]
        for (qid,rotation),records in sorted(per.items()):
            assert records.keys()=={'native_AB','swapped','sequence','text_facts'}
            reference,model=records['native_AB']
            assert all(q['options']==reference['options'] for q,_ in records.values())
            assert reference['sequence_sha256'] and all(records[k][0]['sequence_sha256']==reference['sequence_sha256'] for k in ('sequence','swapped'))
            assert not records['text_facts'][0]['pdb_files'] and not records['text_facts'][0]['sequences']
            seq=records['sequence'][1];facts=records['text_facts'][1];sw=records['swapped'][1]
            assert seq['expected']=='insufficient_evidence' and facts['expected']==model['expected']
            swap_truth={'gained':'lost','lost':'gained','retained':'retained','absent':'absent'}
            assert sw['expected']==swap_truth[model['expected']]
            predicted={k:(v.get('restricted_category') or v['restricted_prediction']) for k,(_,v) in records.items()}
            assert all(r['restricted_correct']==(predicted[k]==r['expected']) for k,(_,r) in records.items())
            measured.append(dict(system=name,question=qid,menu=rotation,truth=model['expected'],
                native_correct=model['restricted_correct'],facts_correct=facts['restricted_correct'],sequence_abstained=seq['restricted_correct'],
                swapped_correct=sw['restricted_correct'],same_after_swap=predicted['native_AB']==predicted['swapped'],
                same_as_sequence=predicted['native_AB']==predicted['sequence'],predictions=predicted))
        change=[r for r in measured if r['truth'] in {'gained','lost'}]
        assert len(change)==6
        summary[title]=dict(questions=9,menu_presentations=18,native_correct=sum(r['native_correct'] for r in measured),
            sequence_correct_abstentions=sum(r['sequence_abstained'] for r in measured),facts_correct=sum(r['facts_correct'] for r in measured),
            only_native=sum(r['native_correct'] and not r['facts_correct'] for r in measured),
            only_facts=sum(r['facts_correct'] and not r['native_correct'] for r in measured),
            changed_native_and_swap_correct=sum(r['native_correct'] and r['swapped_correct'] for r in change),
            changed_same_answer_after_swap=sum(r['same_after_swap'] for r in change),
            score_sha256=sha256(out),prompts_sha256=sha256(requests))
        rows+=measured
    root=ROOT/'review/guide_reaudit_20261121'
    path=root/'full_native_matched_controls.jsonl';write_jsonl(path,rows)
    dump(root/'full_native_matched_summary.json',dict(systems=summary,rows_sha256=sha256(path),total_presentations=len(rows)))
    return summary


if __name__=='__main__':print(run())
