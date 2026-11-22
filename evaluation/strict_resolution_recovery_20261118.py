"""Resolve only the new source cohort's transport failures without rewriting initial audits."""
import json

from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation import strict_resolution_remaining_20261118 as screen
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    parent=ROOT/'experiments/strict_resolution_remaining_20261118'
    prior=ROOT/'review/strict_resolution_remaining_20261118/family_audit.jsonl'
    ids={r['candidate_id'] for r in read_jsonl(prior) if r['status']=='domain_metadata_unresolved'}
    specs=[r for r in load(parent/'candidates.json') if r['physical_sampling_sha256'] in ids]
    name='strict_resolution_recovery_20261118'
    screen.EXP,screen.OUT,screen.RES=[ROOT/d/name for d in ['experiments','review','resources']]
    screen.EXP.mkdir(parents=True,exist_ok=True)
    for name in ['exclusion_registry.json','excluded_sequences.fasta','original_entries.json']:
        body=(parent/name).read_bytes();target=screen.EXP/name
        if target.exists():assert target.read_bytes()==body
        else:target.write_bytes(body)
    freeze(screen.EXP/'protocol.json',dict(
        parent_family_audit_sha256=sha256(prior),parent_candidates_sha256=sha256(parent/'candidates.json'),
        purpose='Retry all and only PDBe mapping transport failures; original cohort and all geometry thresholds retained.',
        strict_screen_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),
        resource_limits=load(parent/'protocol.json')['resource_limits']))
    freeze(screen.EXP/'candidates.json',specs)
    freeze(screen.EXP/'source_sample.json',specs)
    screen.screen()
    result=load(screen.OUT/'summary.json')
    result.update(initial_transport_failures=len(specs),initial_audit_preserved=True,
        still_unresolved=result['metadata_unresolved'])
    dump(screen.OUT/'recovery_summary.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
