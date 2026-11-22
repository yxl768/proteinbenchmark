"""Exhaust unscreened ligand/chain conditions on the same validated deposited constructs."""
from collections import Counter,defaultdict
from itertools import permutations,product
import re
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation import strict_verified_family_states_20261120 as first
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_remaining_ligand_copies_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def run():
    before=load(first.EXP/'selection_protocol.json')
    freeze(EXP/'selection_protocol.json',dict(before,previous_cohort=first.NAME,previous_registration_sha256=sha256(first.EXP/'selection_protocol.json'),
        previous_entry_audit_sha256=sha256(first.OUT/'entry_audit.jsonl'),implementation_sha256=sha256(__file__),
        selection='Reopen the physical-pair-only sampling restriction on the same registered protein constructs. For every previously qualified source entry, enumerate all matching target author-chain copies, every nonbuffer primary CCD present in the ligand reference and absent in the comparison entry, and every different PDB accession for that construct. Remove every historical physical sampling key already tested or selected, preserving new ligand/copy conditions on a previously checked unordered pair. Run every remaining specification without geometric or model-score-based selection. Do not count chain copies as new families or independent structure pairs.'))
    for n in ('exclusion_registry.json','excluded_sequences.fasta','excluded_ECOD_H.json'):
        p=EXP/n;old=first.EXP/n
        if p.is_file():assert sha256(p)==sha256(old)
        else:p.write_bytes(old.read_bytes())
    history=load(ROOT/'review/followup_20261120/strict_and_continuous_reconciliation.json')['source_files_sha256']
    checked_files={p:h for p,h in history.items() if p.endswith('.jsonl')}
    checked_files.update({p:h for p,h in load(ROOT/'review/followup_20261120/latest_strict_search.json')['inputs_sha256'].items() if p.endswith('/geometry_cases.jsonl')})
    known=set();previous_pairs=set()
    for p,h in checked_files.items():
        assert sha256(ROOT/p)==h
        for r in read_jsonl(ROOT/p):
            c=r['candidate'];known.add(c.get('parent_physical_sampling_sha256',c['physical_sampling_sha256']))
            previous_pairs.add(tuple(sorted([c['apo'],c['holo']])))
    for n in (*first.PREVIOUS,first.NAME):
        for r in load(ROOT/'experiments'/n/'source_sample.json'):
            known.add(r['physical_sampling_sha256']);previous_pairs.add(tuple(sorted([r['apo'],r['holo']])))
    entries={}
    for p in (first.RES/'metadata').glob('*.json'):
        if p.name.endswith('.source.json'):continue
        assert sha256(p)==load(p.with_suffix('.source.json'))['sha256']
        entries.update((e['rcsb_id'],e) for e in load(p)['data']['entries'] if e)
    eligible=read_jsonl(first.OUT/'entry_audit.jsonl')
    approved=defaultdict(set)
    for n in first.PARENTS:
        original=load(ROOT/'experiments'/n/'original_entries.json')
        for r in load(ROOT/'experiments'/n/'ecod_qualified_candidates.json'):
            e,=[e for e in original[r['holo']]['polymer_entities'] if r['holo_chain'] in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            chemical=''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())
            approved[r['uniprot_id']].add((first.base.bank.sequence(e),chemical))
    constructs=defaultdict(dict)
    for record in eligible:
        if record['decision']!='qualified_construct':continue
        uid,pdb=record['accession'],record['pdb']
        e=entries[pdb]
        lig={p['pdbx_entity_nonpoly']['comp_id'] for p in e.get('nonpolymer_entities') or []}
        for entity in e['polymer_entities']:
            ident=entity['rcsb_polymer_entity_container_identifiers']
            if uid not in (ident['uniprot_ids'] or []):continue
            k=first.base.bank.sequence(entity),''.join(entity['entity_poly']['pdbx_seq_one_letter_code'].split())
            if k not in approved[uid]:continue
            group=constructs[(uid,k)].setdefault(pdb,(set(),lig))
            group[0].update(ident['auth_asym_ids'])
    solvent=first.base.original.BUFFERS|first.parent.motion.continuous.SOLVENT_CODES
    candidates={};all_possible=set()
    for (uid,_),states in sorted(constructs.items()):
        for a,h in permutations(sorted(states),2):
            ac,al=states[a];hc,hl=states[h]
            for ch_a,ch_h,lig in product(sorted(ac),sorted(hc),sorted(hl-al-solvent)):
                if not re.fullmatch('[A-Z0-9]{1,3}',lig):continue
                key=first.base.original.digest('|'.join((a,h,ch_a,ch_h,lig)));all_possible.add(key)
                if key in known:continue
                candidates[key]=dict(apo=a,holo=h,apo_chain=ch_a,holo_chain=ch_h,ligand=lig,uniprot_id=uid,
                    physical_sampling_sha256=key,cohort='remaining_validated_construct_ligands_and_copies')
    specs=[candidates[k] for k in sorted(candidates)]
    freeze(EXP/'source_sample.json',specs)
    pairs={tuple(sorted((r['apo'],r['holo']))) for r in specs}
    dump(OUT/'selection.json',dict(all_possible_specs=len(all_possible),previously_selected_or_checked=len(all_possible&known),
         selected_specs=len(specs),remaining=0,unordered_pairs=len(pairs),previously_unseen_unordered_pairs=len(pairs-previous_pairs),
         selected_per_accession=dict(Counter(r['uniprot_id'] for r in specs)),
         selected_per_CCD=dict(Counter(r['ligand'] for r in specs))))
    print('LIGAND_COPY_CENSUS',load(OUT/'selection.json'),flush=True)
    parent,base=first.parent,first.base
    parent.EXP=base.EXP=EXP;parent.OUT=base.OUT=OUT;parent.RES=base.RES=RES
    base.fetch_entries=lambda batch:[entries[p] for p in batch]
    parent.metadata();base.qualify_and_measure()
    print('CENSUS_GEOMETRY',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
