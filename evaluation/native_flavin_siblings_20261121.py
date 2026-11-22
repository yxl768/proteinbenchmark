"""Check every exact two-partner sibling of the complete flavin electron-transfer assembly."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from unittest.mock import patch

import gemmi
import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import native_model_partner_pairs_20261121 as parent
from evaluation import native_stable_diffraction_20261120 as diffraction
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_flavin_siblings_20261121'
EXP, OUT, RES=(ROOT/folder/NAME for folder in ('experiments','review','resources'))


def run():
    audited=read_jsonl(parent.OUT/'pairs.jsonl')
    anchor,=[r for r in audited if r['reason']=='no_contact_change_at_frozen_margin']
    a0,b0=anchor['A'],anchor['B']
    accessions=anchor['group'].split('_')[1:]
    assert len(accessions)==2 and a0!=b0
    freeze(EXP/'protocol.json',dict(parent_sha256=sha256(parent.OUT/'pairs.jsonl'),source_pair=[a0,b0],accessions=accessions,
        raw_method=sha256(parent.native.complete_state.__code__.co_filename),diffraction_method=sha256(diffraction.__file__),implementation=sha256(__file__),
        selection='All RCSB entries with both natural flavin-reductase accessions, X-ray <=2.5 A, both exact deposited canonical and chemical constructs matching the anchor, full native biological assembly. Run original changed-contact evaluation on every combination. For full states measure deposited diffraction amplitude correlation and unit-cell differences using the pre-existing native stability criteria. All novel rearranged pairs require independent partner-family review before LLM evaluation.'))
    with ThreadPoolExecutor(max_workers=2) as pool:
        hits=dict(zip(accessions,pool.map(lambda u: sorted(api.search_accession(RES/'accessions',u)),accessions)))
    shared=sorted(set.intersection(*(set(h) for h in hits.values())))
    freeze(EXP/'source_deposits.json',dict(accession_entries=hits,intersection=shared))
    assert {a0,b0}<=set(shared)
    entries=parent.pl.census.entry_metadata(RES/'metadata',shared)
    assert set(entries)==set(shared)
    def chemistry(entry):
        proteins=[e for e in entry['polymer_entities'] or [] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        return sorted((tuple(sorted(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])),
            parent.pl.idx.parent.base.bank.sequence(e),''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())) for e in proteins)
    reference=chemistry(entries[a0]);assert reference==chemistry(entries[b0]) and len(reference)==2
    old_paths={r['pdb']:r for r in read_jsonl(parent.OUT/'states.jsonl')}
    paths={};states={};state_log=[]
    for p in shared:
        row=dict(pdb=p,passed=False);state_log.append(row)
        res=entries[p]['rcsb_entry_info']['resolution_combined'] or []
        if not res or not 0<min(res)<=2.5 or chemistry(entries[p])!=reference:
            row['reason']='resolution_or_deposited_construct';continue
        if p in old_paths:
            path=ROOT/old_paths[p]['filename'];assert sha256(path)==old_paths[p]['sha256']
        else:
            path=RES/'structures'/(p+'.cif');parent.native.fetch('https://files.rcsb.org/download/'+p+'.cif',path)
        block=gemmi.cif.read(str(path)).sole_block()
        assert block.find_value('_entry.id').upper()==p
        if 'X-RAY DIFFRACTION' not in {gemmi.cif.as_string(s) for s in block.find_values('_exptl.method')}:
            row['reason']='not_diffraction';continue
        try:states[p]=parent.native.complete_state(path)
        except (AssertionError,ValueError,KeyError,RuntimeError) as exc:row['reason']=str(exc);continue
        paths[p]=path;row.update(passed=True,raw_sha256=sha256(path),file=path.relative_to(ROOT).as_posix())
    write_jsonl(OUT/'state_audit.jsonl',state_log)
    assert {a0,b0}<=states.keys()
    with patch.object(diffraction,'RES',RES),ThreadPoolExecutor(max_workers=3) as pool:
        sf=dict(pool.map(diffraction.factors,sorted(states)))
    seen={tuple(sorted((r['A'],r['B']))) for r in audited};pairs=[];cases=[]
    for a,b in combinations(sorted(states),2):
        item=dict(A=a,B=b,previously_screened=(a,b) in seen);pairs.append(item)
        try:c=parent.native.make_pair(dict(reference=a,name=anchor['group']),b,states[a],states[b])
        except (AssertionError,ValueError,KeyError) as err:item['geometry']=str(err)
        else:cases.append(c);item['geometry']='changed';item['questions']=len(c['questions'])
        cells=[gemmi.read_structure(str(paths[p])).cell for p in (a,b)]
        x,y=([c.a,c.b,c.c,c.alpha,c.beta,c.gamma] for c in cells)
        length=max(abs(i-j)/min(i,j) for i,j in zip(x[:3],y[:3]));angle=max(abs(i-j) for i,j in zip(x[3:],y[3:]))
        amp,other=sf[a][0],sf[b][0];idx=sorted(amp.keys()&other.keys());frac=len(idx)/min(len(amp),len(other))
        rho=float(np.corrcoef([amp[k] for k in idx],[other[k] for k in idx])[0,1]) if len(idx)>1 else None
        duplicate=length<.0001 and angle<.01 and frac>=.99 and rho is not None and rho>=.9995
        distinct=len(idx)>=3000 and frac>=.50 and (length>=.01 or angle>=.5) and rho is not None and rho<.9995
        item.update(diffraction='distinct' if distinct else 'duplicate' if duplicate else 'unresolved',common_hkl=len(idx),
            overlap_fraction=frac,amplitude_r=rho,cells=[x,y],relative_length_change=length,angle_change_deg=angle,
            diffraction_sha256=[sf[p][2] for p in (a,b)])
    write_jsonl(OUT/'pair_audit.jsonl',pairs);write_jsonl(OUT/'changed_cases_pending_family.jsonl',cases)
    result=dict(shared_deposits=shared,exact_native_states=len(states),complete_state_pairs=len(pairs),previously_unseen_pairs=sum(not r['previously_screened'] for r in pairs),
        changed_pairs=len(cases),geometry=dict(Counter(p['geometry'] for p in pairs)),diffraction=dict(Counter(p['diffraction'] for p in pairs)))
    dump(OUT/'summary.json',result);print('FLAVIN_NATIVE',result)


if __name__=='__main__':run()
