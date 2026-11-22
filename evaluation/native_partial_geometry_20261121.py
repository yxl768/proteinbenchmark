"""Measure copy-invariant contact changes and independently locate missing native-input atoms."""
from collections import Counter, defaultdict
from functools import lru_cache

import gemmi
from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import native_heterocomplexes_20261110 as geometry
from evaluation.pocket_family_blind_20261115 import freeze


NAME='native_partial_geometry_20261121'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
SOURCES=('native_assembly_partners_20261121','native_published_interfaces_20261121','native_complete_metabolism_20261121')
ATOMS=('N','CA','C','O')


def atom_witnesses(path, state):
    block=gemmi.cif.read(str(path)).sole_block()
    rows=block.find('_atom_site.',['label_asym_id','label_seq_id','label_comp_id','label_atom_id',
                                  'label_alt_id','occupancy','pdbx_PDB_model_num'])
    sites=defaultdict(lambda:defaultdict(list))
    for chain,seq,comp,name,alt,occ,model in rows:
        if model=='1' and seq.isdigit() and name in ATOMS:
            sites[chain,int(seq)][name].append((comp,alt,float(occ)))
    result=[]
    for chain_id in sorted({c['label_chain'] for c in state['chains']}):
        copies=[c for c in state['chains'] if c['label_chain']==chain_id]
        seq=copies[0]['sequence']
        invalid=[]
        for idx,aa in enumerate(seq,1):
            reasons={}
            for atom in ATOMS:
                obs=sites[chain_id,idx][atom]
                if not obs: reasons[atom]='missing'
                elif len(obs)!=1 or obs[0][1] not in ('.','?'): reasons[atom]='ambiguous'
                elif abs(obs[0][2]-1)>1e-5: reasons[atom]='partial_occupancy'
                elif gemmi.find_tabulated_residue(obs[0][0]).one_letter_code!=aa: reasons[atom]='residue_identity'
            if reasons:invalid.append(dict(position=idx,atoms=reasons))
        positions={v['position'] for v in invalid}
        assert all(set(range(1,len(seq)+1))-set(c['backbone'])==positions for c in copies),chain_id
        result.append(dict(label_chain=chain_id,copies=len(copies),length=len(seq),invalid_positions=invalid,
                           valid_positions=len(seq)-len(positions)))
    return result


def run():
    files=[ROOT/'review'/source/k for source in SOURCES for k in ('states.jsonl','pair_audit.jsonl')]
    freeze(EXP/'protocol.json',dict(source_files={p.relative_to(ROOT).as_posix():sha256(p) for p in files},implementation=sha256(__file__),
        geometry_implementation=sha256(geometry.__file__),scope='Every registered, distinct source pair. Test observed-coordinate geometry separately from native-input admissibility. Use assembly 1, exact stoichiometry and full partner chemical constructs, require >=80% C-alpha common in each partner across all copies; require 7/9 A contact margins. Retain every reason. Cross-check every missing native N/CA/C/O at each full-sequence position against the atom_site table. Do not fill atoms or count partial coordinates as a native LLM result.'))
    states, provenance, records={},{},{}
    geo.read_cif=lru_cache(maxsize=4)(geo.read_cif)
    for source in SOURCES:
        for r in read_jsonl(ROOT/'review'/source/'states.jsonl'):
            pdb=r['pdb'];path=ROOT/r['file']
            assert sha256(path)==r['sha256']
            if pdb in provenance:
                assert provenance[pdb]['sha256']==r['sha256']
                continue
            row=dict(pdb=pdb,path=r['file'],sha256=r['sha256'],qualified_native_state=r['passed'])
            provenance[pdb]=row
            try:
                state=geometry.state(path,max_chains=12)
                assert len({c['sequence'] for c in state['chains']})==2,'missing_partner'
            except (ValueError,KeyError,AssertionError,RuntimeError) as exc:
                row['partial_geometry_reason']=str(exc)
                continue
            states[pdb]=state
            row['atom_table_check']=atom_witnesses(path,state)
        for r in read_jsonl(ROOT/'review'/source/'pair_audit.jsonl'):
            key=r['A'],r['B']
            assert key==tuple(sorted(key)) and key not in records
            records[key]=dict(source=source,system=r['system'],qualified_native_pair=r['changed'])
    write_jsonl(OUT/'observed_atoms.jsonl',list(provenance.values()))
    audit,questions=[],[]
    for (a,b),r in sorted(records.items()):
        row=dict(r,A=a,B=b,changed=False)
        audit.append(row)
        if a not in states or b not in states:
            row['reason']='state_geometry_or_stoichiometry'
            continue
        try:
            case=geometry.make_pair(dict(reference=a,name=r['system']),b,states[a],states[b])
        except (ValueError,AssertionError,KeyError,RuntimeError) as exc:
            row['reason']=str(exc)
            continue
        row.update(changed=True,category_counts=dict(Counter(q['change'] for q in case['questions'])))
        for q in case['questions']:
            assert (q['change']=='gained') == (q['distances']['A']>=9 and q['distances']['B']<=7)
            assert (q['change']=='lost') == (q['distances']['A']<=7 and q['distances']['B']>=9)
            questions.append(q)
    assert all(r['changed'] or not r['qualified_native_pair'] for r in audit)
    write_jsonl(OUT/'pair_geometry.jsonl',audit)
    write_jsonl(OUT/'observed_contact_questions.jsonl',questions)
    result=dict(structures=len(provenance),pairs=len(audit),rearranged_pairs=sum(r['changed'] for r in audit),
        native_eligible_changed_pairs=sum(r['qualified_native_pair'] for r in audit),
        rearranged_systems=sorted({r['system'] for r in audit if r['changed']}),
        question_counts=dict(Counter(q['change'] for q in questions)),reasons=dict(Counter(r.get('reason','changed') for r in audit)),
        results_sha256={p:sha256(OUT/p) for p in ('observed_atoms.jsonl','pair_geometry.jsonl','observed_contact_questions.jsonl')})
    dump(OUT/'summary.json',result)
    print('OBSERVED_INTERFACES',result,flush=True)


if __name__=='__main__':
    run()
