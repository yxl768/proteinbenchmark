"""Finish the unselected accession stratum of the same archived development source."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import subprocess
import sys

from Bio import SeqIO
from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from evaluation import development_extension_20261118 as dev
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation.pocket_family_blind_20261115 import freeze

PARENT = ROOT / 'experiments/development_extension_20261118'
EXP = ROOT / 'experiments/development_remaining_20261118'
OUT = ROOT / 'review/development_remaining_20261118'
DATA = ROOT / 'datasets/development_remaining_20261118'


def select():
    entries, hashes = source.metadata()
    seen_accessions = {r['uniprot_id'] for r in load(PARENT / 'candidates.json')}
    added = read_jsonl(ROOT / 'datasets/development_extension_20261118/data_manifest/pilot_manifest.jsonl')
    registry = load(PARENT / 'exclusion_registry.json')
    for key in ['CATH', 'Pfam']:
        registry[key] = sorted(set(registry[key]) | {v for r in added for v in r['source_candidate'][key]})
    registry['PDB'] = sorted(set(registry['PDB']) | {r['source_candidate']['pdb_' + s] for r in added for s in 'AB'})
    freeze(EXP / 'exclusion_registry.json', registry)
    sequences = {str(r.seq) for r in SeqIO.parse(str(PARENT / 'excluded_sequences.fasta'), 'fasta')}
    sequences.update(r['sequence'] for r in added)
    body = ''.join('>' + original.digest(s) + '\n' + s + '\n' for s in sorted(sequences))
    fasta = EXP / 'excluded_sequences.fasta'
    if fasta.exists():
        assert fasta.read_text('ascii') == body
    else:
        fasta.write_text(body, encoding='ascii')
    freeze(EXP / 'protocol.json', dict(
        source_metadata_sha256=hashes, previous_candidates_sha256=sha256(PARENT / 'candidates.json'),
        previous_admission_sha256=sha256(ROOT / 'review/development_extension_20261118/admission.lock.json'),
        original_config_sha256=sha256(ROOT / 'configs/pilot.json'), development_only=True,
        selection='Remaining accession stratum: exclude the 240 accessions in the first frozen batch. Same one protein entity, canonical full sequence 50..1200, exactly one UniProt, exact construct grouping. One SHA-selected construct per accession, at most three SHA-ranked distinct PDB pairs; enumerate all remaining accessions. Each accession contributes at most one accepted pair.',
        isolation='Original all-prior-benchmark CATH/Pfam/MMseqs/official ECOD exclusions plus the two newly admitted development families; reserved EED family remains excluded.',
        geometry='Unchanged release_contact_expansion and pilot.json; independent parser and endpoint quality; each admitted pair must retain qualified changed and stable questions.',
        target_additional_pairs=41, model_generations=0, training_updates=0,
        scope='Development-only source expansion, not a new blinded model evaluation. Stronger all-historical-family exclusion is a conservative choice, not an additional MD requirement.'))
    constructs = defaultdict(dict)
    for pdb, entry in sorted(entries.items()):
        proteins = [e for e in entry['polymer_entities'] or []
                    if e['entity_poly']['rcsb_entity_polymer_type'] == 'Protein']
        if len(proteins) != 1 or pdb in registry['PDB']:
            continue
        e = proteins[0]
        seq = source.sequence(e)
        uids = e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        if len(uids) != 1 or uids[0] in seen_accessions or not 50 <= len(seq) <= 1200:
            continue
        if set(seq) - set('ACDEFGHIKLMNPQRSTVWY') or seq in sequences:
            continue
        pf = {v['rcsb_pfam_accession'] for v in e.get('pfams') or []}
        if pf & set(registry['Pfam']):
            continue
        constructs[uids[0], seq][pdb] = e
    groups = defaultdict(list)
    for (uid, seq), states in constructs.items():
        if len(states) >= 2:
            groups[uid].append((seq, states))
    specs = []
    for uid in sorted(groups, key=original.digest):
        seq, states = min(groups[uid], key=lambda item: original.digest(item[0]))
        pairs = sorted(combinations(sorted(states), 2), key=lambda p: original.digest('|'.join(p)))[:3]
        for a, b in pairs:
            ea, eb = states[a], states[b]
            ia, ib = [e['rcsb_polymer_entity_container_identifiers'] for e in (ea, eb)]
            ac, bc = [sorted(i['auth_asym_ids'])[0] for i in (ia, ib)]
            specs.append(dict(apo=a, holo=b, apo_chain=ac, holo_chain=bc,
                physical_sampling_sha256=original.digest('|'.join((a, ac, b, bc))),
                uniprot_id=uid, sequence=seq, source_sequence_length=len(seq),
                family_prescreen='eligible_metadata', reference_entity=ib['entity_id'], target_entity=ia['entity_id'],
                source_pfams=sorted({p['rcsb_pfam_accession'] for e in (ea, eb) for p in e.get('pfams') or []})))
    freeze(EXP / 'candidates.json', specs)
    summary = dict(previous_sampled_accessions=len(seen_accessions), additional_accessions=len(groups),
                   candidate_specs=len(specs), all_remaining_metadata_accessions_enumerated=True)
    dump(OUT / 'selection.json', summary)
    print(json.dumps(summary), flush=True)


def screen():
    dev.EXP, dev.OUT, dev.DATA = EXP, OUT, DATA
    dev.qualify()
    queue = read_jsonl(DATA / 'source.jsonl')
    if queue:
        subprocess.run([sys.executable, '-m', 'conformation_grounding.release_contact_expansion',
            '--network', '--target', '41', '--direct-candidates', str(DATA / 'source.jsonl'),
            '--output-root', str(DATA), '--pair-prefix', 'dev18remain', '--prefetch', '6'], check=True)
    summary = dict(qualification=load(OUT / 'qualification.json'),
        geometry=load(DATA / 'summary.json') if queue else None,
        admission_pending=True, training_updates=0, model_generations=0)
    dump(OUT / 'screen_summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=['select', 'screen'])
    a = p.parse_args()
    (select if a.step == 'select' else screen)()
