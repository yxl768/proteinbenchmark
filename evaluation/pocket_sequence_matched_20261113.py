"""Pair alternate deposits by complete chemical sequence before strict geometry.

Both structures may be ligand-bound. State names never determine opening labels.
"""
from collections import defaultdict, Counter
from itertools import combinations
import hashlib
import gemmi
import numpy as np
from urllib.error import URLError
from conformation_grounding.io import ROOT, load, dump, sha256, read_jsonl, write_jsonl
from evaluation.cryptobench_alternates_20261113 import preflight
from evaluation.crossfamily_pockets_20261110 import examine, RAW

EXP = ROOT / 'experiments/remaining_tasks_20261113'
OUT = ROOT / 'review/remaining_tasks_20261113/pocket_sequence_matched'


def digest(x): return hashlib.sha256(x.encode()).hexdigest()


def freeze():
    source_paths = [EXP / ('cryptobench_' + x + '.json') for x in
                    ('pocket_candidates', 'remaining_candidates', 'alternates_candidates')]
    specs = [r for p in source_paths for r in load(p)]
    protocol = dict(date='2026-11-13', source_candidates_sha256=[sha256(p) for p in source_paths],
        strict_geometry_protocol_sha256=sha256(ROOT / 'experiments/remaining_tasks_20261110/crossfamily_pocket_protocol.json'),
        rationale='Most source apo/holo pairs fail complete deposited chemical sequence equality. Pair alternative deposited ligand-reference structures within the same previously selected UniProt key and exact chemical sequence, without measuring opening before selection.',
        selection='All unique single-author-chain holo entries in the frozen source candidates, exact full chemical sequence and <=800 residues. Enumerate distinct-entry pairs within each UniProt+chemical-sequence cluster. Keep one orientation by minimum SHA256(reference PDB|reference chain|reference ligand|target PDB|target chain). Exclude all previously screened unordered PDB pairs. First 16 remaining pairs per UniProt by that SHA. Freeze every selected candidate before geometry; evaluate all selected candidates.',
        resource_limits=dict(max_target_residues=800, max_assembly_heavy_atoms=16000),
        labels='Same CCD-aware preflight and unchanged strict geometry function as alternate-pair screen. Neither ligand presence nor its source apo/holo name supplies opening labels. No sequence trimming, atom completion or threshold relaxation.',
        scope='Structure curation extension; data discovery has used previous failure reasons. Not a blind model test. UniProt keys are not claimed to be independent families.')
    pp = EXP / 'pocket_sequence_matched_protocol.json'
    if pp.exists(): assert load(pp) == protocol
    else: dump(pp, protocol)
    cp = EXP / 'pocket_sequence_matched_candidates.json'
    if cp.exists(): return protocol, load(cp)
    references = {}
    seen_pairs = {tuple(sorted([r['apo'], r['holo']])) for r in specs}
    for r in specs:
        key = (r['uniprot_id'], r['holo'], r['holo_chain'], r['ligand'])
        references.setdefault(key, dict(pdb=r['holo'], chain=r['holo_chain'], ligand=r['ligand'],
                                       uniprot_id=r['uniprot_id'], title=r['title']))
    parsed = {}; groups = defaultdict(list); exclusions = []
    for k, r in enumerate(references.values(), 1):
        key = (r['pdb'], r['chain'])
        if key not in parsed:
            try:
                st = gemmi.read_structure(str(RAW / (r['pdb'] + '.cif')))
                assert len(st) == 1, 'multiple_models'
                rr = [x for x in st[0][r['chain']] if x.entity_type == gemmi.EntityType.Polymer and x.label_seq is not None]
                label, = {x.subchain for x in rr}
                seq, = [tuple(e.full_sequence) for e in st.entities if label in e.subchains]
                assert len(seq) <= 800, 'target_length_resource_limit'
                parsed[key] = dict(seq=seq, source_sha256=sha256(RAW / (r['pdb'] + '.cif')))
            except (ValueError, RuntimeError, KeyError, AssertionError) as exc:
                parsed[key] = dict(error=str(exc))
        value = parsed[key]
        if 'error' in value:
            exclusions.append(r | dict(reason=value['error'])); continue
        groups[(r['uniprot_id'], value['seq'])].append(r | dict(source_sha256=value['source_sha256']))
        if k % 200 == 0: print('METADATA', k, '/', len(references), flush=True)
    candidates = defaultdict(dict)
    for (uid, seq), refs in groups.items():
        for x, y in combinations(refs, 2):
            if x['pdb'] == y['pdb'] or tuple(sorted([x['pdb'], y['pdb']])) in seen_pairs: continue
            pair_key = tuple(sorted([x['pdb'], y['pdb']]))
            for ref, target in ((x, y), (y, x)):
                h = digest('|'.join([ref['pdb'], ref['chain'], ref['ligand'], target['pdb'], target['chain']]))
                r = dict(apo=target['pdb'], holo=ref['pdb'], apo_chain=target['chain'], holo_chain=ref['chain'],
                         ligand=ref['ligand'], uniprot_id=uid, title=ref['title'], sampling_sha256=h,
                         complete_chemical_sequence_sha256=digest('|'.join(seq)), sequence_length=len(seq),
                         source_sha256={'R':ref['source_sha256'], 'T':target['source_sha256']})
                old = candidates[uid].get(pair_key)
                if old is None or h < old['sampling_sha256']: candidates[uid][pair_key] = r
    selected = sorted([r for vv in candidates.values() for r in sorted(vv.values(), key=lambda x: x['sampling_sha256'])[:16]], key=lambda x:x['sampling_sha256'])
    dump(cp, selected)
    dump(OUT / 'selection_audit.json', dict(reference_records=len(references), unique_entry_chains=len(parsed),
        exclusions=exclusions, exact_sequence_clusters=len(groups), eligible_pair_counts={k:len(v) for k,v in candidates.items()},
        selected=len(selected), selected_sampling_keys=len(candidates), candidates_sha256=sha256(cp), protocol_sha256=sha256(pp)))
    return protocol, selected


def main():
    protocol, selected = freeze()
    print('FROZEN_SEQUENCE_MATCHED', len(selected), 'pairs', len({r['uniprot_id'] for r in selected}), 'keys', flush=True)
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
    rows=read_jsonl(OUT/'cases.jsonl') if (OUT/'cases.jsonl').exists() else []
    measures=read_jsonl(OUT/'sensitivity.jsonl') if (OUT/'sensitivity.jsonl').exists() else []
    assert [r['sampling_sha256'] for r in rows]==[r['sampling_sha256'] for r in selected[:len(rows)]]
    for spec in selected[len(rows):]:
        row=dict(id=spec['apo'],pdb=[spec['holo'],spec['apo']],classification='evidence_insufficient')
        try:
            for side,key in [('R','holo'),('T','apo')]: assert sha256(RAW/(spec[key]+'.cif'))==spec['source_sha256'][side]
            pf=preflight(spec,protocol['resource_limits'])
            if pf['eligible']:
                row,mm=examine(spec,mc)
                for m in mm:m['sampling_sha256']=spec['sampling_sha256']
                measures.extend(mm)
                if 'aperture' in row: assert row['aperture']==pf['aperture'] and row['local_defects']==pf['local_defects']
            else:row['reason']=pf['reason']
            row['preflight']=pf
        except (ValueError,KeyError,RuntimeError) as exc:row['reason']=str(exc)
        except (URLError,OSError) as exc:row.update(reason='source_download_failure_during_preflight',source_error=str(exc))
        row.update(sampling_sha256=spec['sampling_sha256'],uniprot_id=spec['uniprot_id'],source='Alternate reference deposits paired by complete chemical sequence before strict geometry')
        rows.append(row);write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'sensitivity.jsonl',measures)
        if len(rows)%20==0 or 'checks' in row:print('SEQUENCE_MATCHED',len(rows),'/',len(selected),row['pdb'],row['classification'],row.get('reason'),row.get('checks'),flush=True)
    summary=dict(candidates=len(selected),screened=len(rows),complete=len(rows)==len(selected),
        sampling_keys=len({r['uniprot_id'] for r in selected}),strict_relative_labels=sum(r['classification']!='evidence_insufficient' for r in rows),
        conditions=len(measures),full_geometry_candidates=sum('checks' in r for r in rows),reasons=dict(Counter(r.get('reason','measured') for r in rows)),
        protocol_sha256=sha256(EXP/'pocket_sequence_matched_protocol.json'),candidates_sha256=sha256(EXP/'pocket_sequence_matched_candidates.json'))
    dump(OUT/'summary.json',summary);print(summary,flush=True)


if __name__=='__main__':main()
