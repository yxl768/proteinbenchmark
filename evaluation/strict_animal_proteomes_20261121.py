"""Search the remaining seven animal reference proteomes with the frozen pocket tests."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import audit_e6_heldout_families_20261121 as exposure
from evaluation import strict_lab_metabolism_20261120 as lab
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'strict_animal_proteomes_20261121'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments','review','resources'))
SOURCE = lab.previous.PREVIOUS
TAXA = (9823,10116,9031,9796,9986,7955,7227)
EARLIER = (*lab.COHORTS,lab.NAME,'strict_verified_family_states_20261120','strict_remaining_ligand_copies_20261121')


def add_exposures(folder):
    registry = load(SOURCE/'exclusion_registry.json')
    pids, cath, pfam = (set(registry[k]) for k in ('PDB','CATH','Pfam'))
    ecod = set(map(tuple,load(SOURCE/'excluded_ECOD_H.json')))
    seqs = {str(row.seq) for row in SeqIO.parse(SOURCE/'excluded_sequences.fasta','fasta')}
    binds = ROOT/'datasets/development100_20261119/raw_bindings.jsonl'
    extra = {Path(raw['path']).stem.upper() for row in read_jsonl(binds) for raw in row['raw'].values()}
    assert len(extra)==172
    extra.update(('5CIC','5CID'))
    annotated = set()
    for path in exposure.RES.glob('*.source.json'):
        payload = path.with_name(path.name.removesuffix('.source.json')+'.json')
        assert sha256(payload)==load(path)['sha256']
        for e in load(payload)['data']['entries']:
            if not e or e['rcsb_id'] not in extra:continue
            annotated.add(e['rcsb_id'])
            for entity in e['polymer_entities']:
                if entity['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
                seqs.add(''.join(entity['entity_poly']['pdbx_seq_one_letter_code_can'].split()))
                pfam.update(x['rcsb_pfam_accession'] for x in entity.get('pfams') or [])
                for inst in entity['polymer_entity_instances']:
                    cath.update(n['id'] for a in inst['rcsb_polymer_instance_annotation'] or [] if a['type']=='CATH'
                                for n in a['annotation_lineage'] or [] if n['depth']==4)
    assert annotated==extra
    for value in official_chain_mapper(extra).values():ecod.update(map(tuple,value['domain_keys']))
    registry.update(PDB=sorted(pids|extra),CATH=sorted(cath),Pfam=sorted(pfam),
        actual_E6_development_pairs=100,additional_structure_sources=sorted(extra),
        expanded_training_binding_sha256=sha256(binds),additional_scope='All annotated protein entities of the 100 actual E6 pool pairs and the new four-chain native control, in addition to the existing all-history isolation registry.')
    freeze(folder/'exclusion_registry.json',registry);freeze(folder/'excluded_ECOD_H.json',sorted(map(list,ecod)))
    fasta=folder/'excluded_sequences.fasta';body=''.join(f'>{exposure.seq_id(s)}\n{s}\n' for s in sorted(seqs))
    if fasta.is_file():assert fasta.read_text('ascii')==body
    else:fasta.write_text(body,encoding='ascii')
    return registry


def previous_pairs(plan):
    pairs=set();receipts={}
    for rel,h in plan['geometry_exclusions'].items():
        assert sha256(ROOT/rel)==h
        for r in read_jsonl(ROOT/rel):pairs.add(tuple(sorted((r['candidate']['apo'],r['candidate']['holo']))))
    for name in EARLIER:
        p=ROOT/'experiments'/name/'source_sample.json';receipts[p.relative_to(ROOT).as_posix()]=sha256(p)
        pairs.update(tuple(sorted((r['apo'],r['holo']))) for r in load(p))
    return pairs,receipts


def run():
    parent=lab.previous
    prior=load(SOURCE/'selection_protocol.json')
    seen,receipts=previous_pairs(prior)
    freeze(EXP/'selection_protocol.json',dict(prior,source=load(parent.base.bank.source.RES/'data_receipt.json'),
        selection='All reviewed accessions of the seven remaining non-overlapping animal taxa in the original depositor-organism scope. Screen the entire CryptoBank experimental-pair source, using the exact earlier row filters, highest author local motion per unseen physical pair, and all eligible pairs. Strict prospective all-project exclusion now also includes every E6 development PDB and its annotated protein partners. Identical chemical constructs, complete local atoms, fixed ligand association, all applicable grid/probe/fit/assembly settings and the original strict classifier.',
        taxa=list(TAXA),earlier_selection_sha256=receipts,discovery_code_sha256=sha256(__file__),
        source_reader_sha256=sha256(lab.__file__),geometry_driver_sha256=sha256(parent.base.measure.__file__)))
    reg=add_exposures(EXP)
    assert reg['actual_E6_development_pairs']==100
    if not (EXP/'source_sample.json').is_file():
        with patch.multiple(parent,TAXA=TAXA,RES=RES):uids=parent.accessions()
        with patch.multiple(lab,EXP=EXP,OUT=OUT,RES=RES):
            n,matched,nspec,families,exclusions=lab.eligible_source(uids,seen,reg)
        selected=[dict(r,cohort=NAME) for group in sorted(families) for r in families[group]]
        assert len(selected)==len({tuple(sorted((r['apo'],r['holo']))) for r in selected})
        freeze(EXP/'source_sample.json',selected)
        dump(OUT/'selection.json',dict(source_rows=n,reviewed_accessions=len(uids),matched_source_rows=matched,
             unused_specs=nspec,selected_specs=len(selected),previous_physical_pairs=len(seen),source_domain_sets=len(families),
             selected_accessions=dict(Counter(r['uniprot_id'] for r in selected)),exclusions=dict(exclusions),
             taxa_source_sha256={str(t):sha256(RES/'taxonomy'/f'{t}.tsv') for t in TAXA},unexamined_eligible_pairs=0))
    print('SELECTED',load(OUT/'selection.json'),flush=True)
    parent.parent.EXP=parent.base.EXP=EXP;parent.parent.OUT=parent.base.OUT=OUT;parent.parent.RES=parent.base.RES=RES
    parent.base.fetch_entries=lambda batch:parent.api.entries(RES/'metadata',batch)
    parent.parent.metadata();parent.base.qualify_and_measure()
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
