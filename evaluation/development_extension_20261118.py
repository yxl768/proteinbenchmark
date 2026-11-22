"""Acquire an additional development cohort with the existing contact evaluator."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

from Bio import SeqIO
from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from conformation_grounding import release_domain_reaudit as ecod
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as domains

EXP = ROOT / 'experiments/development_extension_20261118'
OUT = ROOT / 'review/development_extension_20261118'
DATA = ROOT / 'datasets/development_extension_20261118'
PARENT = ROOT / 'experiments/strict_reference_extension_20261118'


def select():
    entries, hashes = source.metadata()
    registry = load(PARENT / 'exclusion_registry.json')
    # Reserve the independent reference-directed pocket family for future testing.
    references = load(PARENT / 'references.json')
    registry['CATH'] = sorted(set(registry['CATH']) | {
        key for row in references for key in row['conservative_family'][5:].split(',')})
    registry['Pfam'] = sorted(set(registry['Pfam']) | {
        key for row in references for key in row['source_pfams']})
    family.freeze(EXP / 'exclusion_registry.json', registry)
    sequences = {str(row.seq) for row in SeqIO.parse(str(PARENT / 'excluded_sequences.fasta'), 'fasta')}
    sequences.update(row['sequence'] for row in references)
    fasta = ''.join('>' + original.digest(seq) + '\n' + seq + '\n' for seq in sorted(sequences))
    path = EXP / 'excluded_sequences.fasta'
    if path.exists():
        assert path.read_text(encoding='ascii') == fasta
    else:
        path.write_text(fasta, encoding='ascii')
    protocol = dict(
        original_config_sha256=sha256(ROOT / 'configs/pilot.json'),
        source_metadata_sha256=hashes,
        target_additional_pairs=43,
        selection='Archived experimental PDB metadata, one protein entity per entry, canonical full sequence of 50 to 1200 residues, one UniProt accession. Exclude previously used PDBs, sequences and families. Choose one exact construct per accession, then at most three SHA-ranked distinct PDB pairs per accession. First 240 accessions by SHA are the frozen acquisition cohort. Each accession and exact sequence can contribute one accepted pair.',
        development_only=True,
        isolation='Conservatively exclude all prior benchmark members, both geometric aperture panels, all five native panel families and the reserved EED pocket reference family. Apply existing CATH/Pfam, MMseqs whole/local homology and official ECOD H-group checks before contact geometry.',
        geometry='Reuse release_contact_expansion and configs/pilot.json unchanged, including independent parser, endpoint quality and deterministic controls. Admit only quality-qualified questions, requiring changed and stable questions per pair.',
        model_generations=0,
        training_updates=0)
    family.freeze(EXP / 'protocol.json', protocol)
    grouped = defaultdict(dict)
    known_pdb = set(registry['PDB'])
    known_pfam = set(registry['Pfam'])
    for pdb, entry in sorted(entries.items()):
        proteins = [e for e in entry['polymer_entities'] or []
                    if e['entity_poly']['rcsb_entity_polymer_type'] == 'Protein']
        if len(proteins) != 1 or pdb in known_pdb:
            continue
        entity = proteins[0]
        seq = source.sequence(entity)
        ids = entity['rcsb_polymer_entity_container_identifiers']
        accessions = ids['uniprot_ids'] or []
        pfams = {p['rcsb_pfam_accession'] for p in entity.get('pfams') or []}
        if len(accessions) != 1 or not 50 <= len(seq) <= 1200:
            continue
        if set(seq) - set('ACDEFGHIKLMNPQRSTVWY') or seq in sequences or pfams & known_pfam:
            continue
        grouped[(accessions[0], seq)][pdb] = entity
    by_accession = defaultdict(list)
    for (accession, seq), states in grouped.items():
        if len(states) >= 2:
            by_accession[accession].append((seq, states))
    candidates = []
    for accession in sorted(by_accession, key=original.digest)[:240]:
        seq, states = min(by_accession[accession], key=lambda item: original.digest(item[0]))
        pairs = sorted(combinations(sorted(states), 2), key=lambda pair: original.digest('|'.join(pair)))[:3]
        for a, b in pairs:
            ea, eb = states[a], states[b]
            ia, ib = [e['rcsb_polymer_entity_container_identifiers'] for e in (ea, eb)]
            ac, bc = [sorted(ids['auth_asym_ids'])[0] for ids in (ia, ib)]
            key = original.digest('|'.join((a, ac, b, bc)))
            candidates.append(dict(
                apo=a, holo=b, apo_chain=ac, holo_chain=bc,
                physical_sampling_sha256=key, uniprot_id=accession, sequence=seq,
                source_sequence_length=len(seq), family_prescreen='eligible_metadata',
                reference_entity=ib['entity_id'], target_entity=ia['entity_id'],
                source_pfams=sorted({p['rcsb_pfam_accession'] for e in (ea, eb) for p in e.get('pfams') or []})))
    family.freeze(EXP / 'candidates.json', candidates)
    report = dict(archived_entries=len(entries),eligible_constructs=sum(map(len, by_accession.values())),
                  eligible_accessions=len(by_accession), selected_specs=len(candidates),
                  selected_accessions=len({c['uniprot_id'] for c in candidates}))
    dump(OUT / 'selection.json', report)
    print(json.dumps(report), flush=True)


def qualify():
    family.EXP = domains.EXP = EXP
    family.OUT = domains.OUT = OUT
    family.family_audit()
    domains.qualify()
    specs = load(EXP / 'qualified_candidates.json')
    registry = load(EXP / 'exclusion_registry.json')
    ids = {s[k] for s in specs for k in ('apo', 'holo')}
    # Include recently evaluated families in the pinned official domain audit.
    mappings = ecod.official_chain_mapper(ids | set(registry['PDB']))
    excluded = {tuple(key) for row in read_jsonl(ROOT / 'splits/release_joint_v3/members.jsonl')
                for key in row['domain_keys'] if key[0] == 'ECOD_OFFICIAL_H'}
    for (pdb, chain), value in mappings.items():
        if pdb in registry['PDB']:
            excluded.update(tuple(key) for key in value['domain_keys'])
    audit = []
    queue = []
    for spec in specs:
        keys = [set(tuple(key) for key in mappings.get((spec[p], spec[c]), {}).get('domain_keys', []))
                for p, c in [('apo', 'apo_chain'), ('holo', 'holo_chain')]]
        reason = 'pass'
        if not all(keys) or keys[0] != keys[1]:
            reason = 'official_ECOD_missing_or_discordant'
        elif set.union(*keys) & excluded:
            reason = 'official_ECOD_prior_benchmark_overlap'
        audit.append(dict(candidate_id=spec['physical_sampling_sha256'], reason=reason,
                          ECOD_by_state=[sorted(k) for k in keys]))
        if reason != 'pass':
            continue
        queue.append(dict(source='PDB_direct', source_group=spec['uniprot_id'],
            sequence_group_id=original.digest(spec['sequence']), candidate_id=spec['physical_sampling_sha256'],
            pdb_A=spec['apo'], pdb_B=spec['holo'],
            reference_A=dict(kind='auth', chain=spec['apo_chain']),
            reference_B=dict(kind='auth', chain=spec['holo_chain']),
            CATH=spec['conservative_family'][5:].split(','), Pfam=spec['source_pfams'],
            ECOD_H=sorted(keys[0])))
    write_jsonl(OUT / 'official_ECOD_audit.jsonl', audit)
    DATA.mkdir(parents=True, exist_ok=True)
    queue.sort(key=lambda row: (original.digest(row['source_group']), row['candidate_id']))
    target = DATA / 'source.jsonl'
    if target.exists():
        assert read_jsonl(target) == queue
    else:
        write_jsonl(target, queue)
    report = dict(cath_qualified=len(specs), ecod_qualified=len(queue),
                  qualified_accessions=len({q['source_group'] for q in queue}),
                  ecod_reasons=dict(Counter(r['reason'] for r in audit)))
    dump(OUT / 'qualification.json', report)
    print(json.dumps(report), flush=True)


def generate():
    subprocess.run([sys.executable, '-m', 'conformation_grounding.release_contact_expansion',
                    '--network', '--target', '43', '--direct-candidates', str(DATA / 'source.jsonl'),
                    '--output-root', str(DATA), '--pair-prefix', 'dev18', '--prefetch', '6'], check=True)
    evidence = read_jsonl(DATA / 'review/independent_evidence.jsonl')
    accepted = read_jsonl(DATA / 'data_manifest/pilot_manifest.jsonl')
    labels = read_jsonl(DATA / 'labels_private/pilot_labels.jsonl')
    good = {r['question_id'] for r in evidence if r['quality_qualified']}
    usable = [row for row in labels if row['question_id'] in good]
    assert {r['pair_id'] for r in usable} == {r['pair_id'] for r in accepted}
    assert len({r['sequence_group_id'] for r in accepted}) == len(accepted)
    assert len({r['source_group'] for r in accepted}) == len(accepted)
    write_jsonl(DATA / 'labels_private/development_qualified.jsonl', usable)
    report = dict(new_pairs=len(accepted), new_questions=len(usable),
                  previous_pairs=57, previous_questions=606,
                  total_development_pairs=57 + len(accepted),
                  total_development_questions=606 + len(usable),
                  minimum_100_pair_target_reached=57 + len(accepted) >= 100,
                  model_generations=0, training_updates=0,
                  cohort='additional_development_only',
                  source_sha256=sha256(DATA / 'source.jsonl'),
                  question_sha256=sha256(DATA / 'labels_private/development_qualified.jsonl'))
    dump(OUT / 'summary.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['select', 'qualify', 'generate'])
    args = parser.parse_args()
    {'select': select, 'qualify': qualify, 'generate': generate}[args.step]()
