"""Recompute every selected development distance from deposited mmCIF coordinates."""
from collections import Counter
import json
import math
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from conformation_grounding.geometry import read_chain


def main():
    folder=ROOT/'datasets/development100_20261119'
    bindings=read_jsonl(folder/'raw_bindings.jsonl')
    questions=read_jsonl(folder/'questions.jsonl')
    gold={r['question_id']:r for r in read_jsonl(folder/'labels_private/selected_gold.jsonl')}
    by_pair={r['pair_id']:r for r in bindings}
    assert len(bindings)==len(by_pair)==100 and len(questions)==len(gold)==1024
    assert len({r['group'] for r in bindings})==21
    parsed={};max_error=0.;labels=Counter()
    for r in bindings:
        states={}
        for s in 'AB':
            f=r['raw'][s];p=ROOT/f['path'];assert sha256(p)==f['sha256']
            states[s]=read_chain(p,dict(kind='auth',chain=f['auth_chain']))
        assert states['A']['chemical_sequence']==states['B']['chemical_sequence']
        n=ROOT/r['normalized'];assert sha256(n)==r['normalized_sha256']
        normalized=load(n)
        assert states['A']['sequence']==states['B']['sequence']==normalized['sequence']
        parsed[r['pair_id']]=states
    for q in questions:
        states=parsed[q['pair_id']];a,b=q['query_residues'];dist={}
        for side in 'AB':
            state=states[side]
            assert a in state['coords'] and b in state['coords']
            dist[side]=math.dist(state['independent'][a],state['independent'][b])
            max_error=max(max_error,abs(dist[side]-gold[q['question_id']]['distances'][side]))
        contact={s:dist[s]<q['cutoff_angstrom'] for s in 'AB'}
        label=('retained' if contact['A'] else 'absent') if contact['A']==contact['B'] else ('gained' if contact['B'] else 'lost')
        assert label==gold[q['question_id']]['change']
        labels[label]+=1
    assert max_error<1e-8
    result=dict(passed=True,pairs=100,questions=1024,conservative_groups=21,raw_states_reparsed=200,
        parsers='Biopython MMCIF2Dict and independent Gemmi mapping, including all CA agreement in read_chain',
        max_distance_error_A=max_error,label_counts=dict(labels),model_outputs=0,training_updates=0,
        scope='Raw chemical sequence, atom mapping and contact-label replay. Existing quality/admission certificates remain separate; this replay does not create a new model evaluation or new family split.')
    dump(ROOT/'review/completion_20261119/development100_coordinate_replay.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
