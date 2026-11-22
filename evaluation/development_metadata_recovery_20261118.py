"""Resolve the three transport-only exclusions without rewriting the initial cohort."""
import json
import subprocess
import sys

from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256
from evaluation import development_extension_20261118 as dev
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    original = ROOT / 'experiments/development_extension_20261118'
    audit = ROOT / 'review/development_extension_20261118/family_audit.jsonl'
    keys = {r['candidate_id'] for r in read_jsonl(audit)
            if r['status'] == 'domain_metadata_unresolved'}
    specs = [r for r in load(original / 'candidates.json') if r['physical_sampling_sha256'] in keys]
    dev.EXP = ROOT / 'experiments/development_metadata_recovery_20261118'
    dev.OUT = ROOT / 'review/development_metadata_recovery_20261118'
    dev.DATA = ROOT / 'datasets/development_metadata_recovery_20261118'
    dev.EXP.mkdir(parents=True, exist_ok=True)
    for name in ['exclusion_registry.json', 'excluded_sequences.fasta']:
        path = dev.EXP / name
        body = (original / name).read_bytes()
        if path.exists():
            assert path.read_bytes() == body
        else:
            path.write_bytes(body)
    freeze(dev.EXP / 'candidates.json', specs)
    freeze(dev.EXP / 'protocol.json', dict(
        parent_audit_sha256=sha256(audit), parent_candidates_sha256=sha256(original / 'candidates.json'),
        purpose='Retry only the three candidate specifications whose original PDBe metadata fetch failed. Preserve originals and use unchanged family/geometry rules.',
        model_outputs_used=False, prior_scores_changed=False, development_only=True))
    dev.qualify()
    queue = read_jsonl(dev.DATA / 'source.jsonl')
    if queue:
        subprocess.run([sys.executable, '-m', 'conformation_grounding.release_contact_expansion',
            '--network', '--target', '3', '--direct-candidates', str(dev.DATA / 'source.jsonl'),
            '--output-root', str(dev.DATA), '--pair-prefix', 'dev18recovery', '--prefetch', '3'], check=True)
    result = dict(initial_metadata_failures=len(specs),
        still_unresolved=load(dev.OUT / 'family_summary.json')['status_counts'].get('domain_metadata_unresolved', 0),
        qualified_for_geometry=len(queue), qualification=load(dev.OUT / 'qualification.json'),
        geometry=load(dev.DATA / 'summary.json') if queue else None,
        model_generations=0, new_training_updates=0, originals_unchanged=True)
    dump(dev.OUT / 'recovery_summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
