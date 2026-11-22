"""Offline independent raw-mmCIF reproduction for the clean public contact export."""
from __future__ import annotations
import argparse
import math
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .io import read_jsonl,load,dump,sha256,stamp
from .week2_contact_gate import read_primary,read_verifier,primary_distance,verifier_distance,primary_contact,verifier_contact,control_cases
from .publication_contact import compare_parsers, assess_endpoint, deposited_chemistry, known_preparation_reasons,label_reasons
from .geometry import CANONICAL
from .week1_quality_followup import read_atoms,b_statistics,unique_atom,peptide_measurement


def contained(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Path outside bundle')
    return path


def strict_jsonl(path):
    def reject_constant(value):raise ValueError('Nonfinite JSON constant: '+value)
    return [json.loads(line,parse_constant=reject_constant) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def verify(root,output):
    if not __debug__:raise RuntimeError('Verification requires Python without -O; assertions must remain enabled')
    root=Path(root).resolve();output=Path(output)
    pairs=strict_jsonl(root/'contact/manifest.jsonl');labels=strict_jsonl(root/'contact/labels.jsonl')
    assert len({p['pair_id'] for p in pairs})==len(pairs),'Duplicate pair_id'
    grouped=defaultdict(list)
    for row in labels:grouped[row['pair_id']].append(row)
    assert len({q['question_id'] for q in labels})==len(labels)
    assert set(grouped)=={p['pair_id'] for p in pairs}
    errors=[];ncontrols=0;parser_states=0;max_error=0.
    for pair in pairs:
        assert set(pair['raw_states'])=={'A','B'}
        assert pair['questions']==len(grouped[pair['pair_id']])
        changes={q['change'] for q in grouped[pair['pair_id']]}
        assert pair['has_changed_and_stable']==bool(changes&{'gained','lost'} and changes&{'absent','retained'})
        parsed={};independent={};quality={}
        assert not known_preparation_reasons(pair['raw_states']['A']['pdb_id'],pair['raw_states']['B']['pdb_id'])
        for s,ref in pair['raw_states'].items():
            raw=contained(root,ref['path']);assert sha256(raw)==ref['sha256']
            p=read_primary(raw,ref['auth_chain'],ref['label_chain'])
            v=read_verifier(raw,ref['auth_chain'],ref['label_chain']);compare_parsers(p,v)
            parsed[s]=p;independent[s]=v;parser_states+=1
            document=MMCIF2Dict(str(raw))
            assert document['_entry.id'][0].lower()==ref['pdb_id'].lower(),'Raw PDB identity mismatch'
            assert set(document['_atom_site.pdbx_PDB_model_num'])=={'1'},'Expected exactly deposited model 1'
            atoms=read_atoms(document,ref['label_chain'])
            values=[a['B'] for residue in atoms.values() if (a:=unique_atom(residue,'CA')) is not None and math.isfinite(a['B'])]
            stats=b_statistics(values) if values else {'median':0.,'MAD':0.,'p90':0.,'n':0,'fraction_above_80':None}
            bonds={n:peptide_measurement(atoms[n],atoms[n+1]) for n in atoms if n+1 in atoms}
            chemistry=deposited_chemistry(document,ref['auth_chain'],ref['label_chain'])
            assert not chemistry['quarantine_reasons']
            quality[s]=(atoms,bonds,stats,chemistry)
        assert parsed['A']['chemical_sequence']==parsed['B']['chemical_sequence']
        sequence=''.join(CANONICAL[monomer] for monomer in parsed['A']['chemical_sequence'])
        assert sequence==pair['sequence']
        assert hashlib.sha256(sequence.encode()).hexdigest()==pair['sequence_group_id']
        assert quality['A'][3]['disulfide_topology']==quality['B'][3]['disulfide_topology']
        for q in grouped[pair['pair_id']]:
            pos=q['positions'];groups=[[n] for n in pos]
            a=primary_distance(parsed['A']['coords'],groups);b=primary_distance(parsed['B']['coords'],groups)
            va=verifier_distance(independent['A']['coords'],groups);vb=verifier_distance(independent['B']['coords'],groups)
            error=max(abs(a-va),abs(b-vb),abs(a-q['distances']['A']),abs(b-q['distances']['B']))
            max_error=max(error,max_error)
            assert error<1e-8,(q['question_id'],error)
            label=primary_contact(a,b)
            assert label['change']==verifier_contact(va,vb)['change']==q['change']
            assert not label_reasons(pos,label,{'A':a,'B':b})
            assert q['contact_A']==(a<8) and q['contact_B']==(b<8)
            assert q['quality_qualified'] and not q['quarantine_reasons']
            for state in ('A','B'):
                atoms,bonds,stats,_=quality[state]
                assert not assess_endpoint(pos,parsed[state],atoms,bonds,stats)[1]
                witnesses=q['atom_witnesses'][state]
                assert len(witnesses)==len(pos) and {w['position'] for w in witnesses}==set(pos)
                for witness in q['atom_witnesses'][state]:
                    n=witness['position']
                    assert witness['primary']==parsed[state]['mapping'][n]
                    assert witness['independent']==independent[state]['mapping'][n]
                    xyz=witness.get('primary_xyz',witness.get('xyz'))
                    iv=witness.get('independent_xyz')
                    assert xyz is not None and iv is not None
                    assert len(xyz)==3 and len(iv)==3
                    assert all(math.isfinite(value) for value in xyz+iv)
                    assert max(abs(x-y) for x,y in zip(xyz,parsed[state]['coords'][n]))<1e-10
                    assert max(abs(x-y) for x,y in zip(iv,independent[state]['coords'][n]))<1e-10
            coords={s:{n:parsed[s]['coords'][n] for n in pos} for s in ('A','B')}
            checks=control_cases(q['question_id'],'contact',coords['A'],coords['B'],groups)
            assert all(c['passed'] for c in checks);ncontrols+=len(checks)
    summary={'created_at_utc':stamp(),'pairs':len(pairs),'questions':len(labels),'raw_parser_states':parser_states,
        'deterministic_controls_passed':ncontrols,'max_independent_and_stored_error_angstrom':max_error,
        'raw_atom_witnesses_verified':True,'endpoint_and_deposited_chemistry_quality_recomputed':True,
        'network_requests':0,'scope':'raw geometry, atom mapping, endpoints and deposited chemistry; no human or biological signoff'}
    dump(output,summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(verify(a.root,a.output))
