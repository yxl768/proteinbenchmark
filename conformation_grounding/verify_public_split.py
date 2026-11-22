"""Offline public graph consistency check, Python standard library only.

This verifies published graph constraints and exposure separation. It does not
claim to reconstruct restricted upstream pair selections or hidden model runs.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def components(nodes,edges,dependency=False):
    adjacent={n:set() for n in nodes}
    for edge in edges:
        if dependency and not edge['dependency']:continue
        a,b=edge['a'],edge['b']
        if a not in adjacent or b not in adjacent:raise ValueError('Unknown graph endpoint')
        adjacent[a].add(b);adjacent[b].add(a)
    seen=set();groups=[]
    for start in sorted(adjacent):
        if start in seen:continue
        stack=[start];group=set()
        while stack:
            item=stack.pop()
            if item in seen:continue
            seen.add(item);group.add(item);stack.extend(adjacent[item]-seen)
        groups.append(group)
    return groups


def verify_records(nodes,edges,version_constraints=()):
    index={n['member_id']:n for n in nodes}
    if len(index)!=len(nodes):raise ValueError('Duplicate node')
    visible_owners=defaultdict(list);visible_versions=defaultdict(list)
    for n in nodes:
        if n.get('historical_split') not in (None,'test_candidate') and not n['partition_exposed']:
            raise ValueError('Historical development role lost exposure')
        if (n.get('model_exposure_kinds') or n.get('has_completed_model_evidence')) and not n['partition_exposed']:
            raise ValueError('Completed model history lost exposure')
        keys=[('domain',tuple(k)) for k in n.get('domain_keys',[])]
        for kind,version,identifier in n.get('domain_keys',[]):
            visible_versions[(kind,identifier)].append((version,n['homology_component_id']))
        keys += [('exact_sequence',k) for k in n.get('sequence_group_ids',[])]
        keys += [('shared_PDB',k.upper()) for k in n.get('pdb_ids',[])]
        keys += [('source_group',k) for k in n.get('source_groups',[])]
        keys += [('withheld_domain',k) for k in n.get('withheld_domain_key_constraints',[])]
        for key in set(keys):visible_owners[key].append(n)
    for (kind,value),owners in visible_owners.items():
        if len({n['homology_component_id'] for n in owners})!=1:
            raise ValueError('Public shared key omitted from homology graph: '+kind)
        if kind in ('exact_sequence','shared_PDB','source_group') and len({n['dependency_group_id'] for n in owners})!=1:
            raise ValueError('Public dependency omitted: '+kind)
    for dependency,field in [(False,'homology_component_id'),(True,'dependency_group_id')]:
        groups=components(index,edges,dependency);recorded=defaultdict(set)
        for node in nodes:recorded[node[field]].add(node['member_id'])
        if {frozenset(g) for g in groups}!={frozenset(g) for g in recorded.values()}:
            raise ValueError('Published component does not match graph: '+field)
        if not dependency:
            for group in groups:
                exposed=any(index[n]['partition_exposed'] for n in group)
                for mid in group:
                    n=index[mid]
                    if n['component_contains_exposed']!=exposed:raise ValueError('Exposure flag mismatch')
                    if n['recommended_partition']=='heldout_candidate_not_authorized':
                        if exposed:raise ValueError('Heldout reaches historical exposure')
                        if not n['both_states_annotated']:raise ValueError('Heldout lacks domain evidence')
                        if n['component_version_equivalence_unresolved']:raise ValueError('Heldout version unresolved')
                        if n.get('component_official_mapping_unresolved'):raise ValueError('Heldout official mapping unresolved')
                    if n.get('evaluation_authorized'):raise ValueError('Unexpected evaluation authorization')
    # Different-version identifiers are not asserted to be homologous, but a
    # potential bridge to historical exposure must still block held-out use.
    possible=defaultdict(set)
    for values in visible_versions.values():
        if len({version for version,_ in values})<2:continue
        groups={group for _,group in values}
        for group in groups:possible[group].update(groups)
    for conflict in version_constraints:
        ids=conflict['member_ids']
        if any(mid not in index for mid in ids):raise ValueError('Unknown version-constraint endpoint')
        groups={index[mid]['homology_component_id'] for mid in ids}
        if groups!=set(conflict['homology_component_ids']):raise ValueError('Version-constraint group mismatch')
        for group in groups:possible[group].update(groups)
    reached={n['homology_component_id'] for n in nodes if n['partition_exposed']};stack=list(reached)
    while stack:
        current=stack.pop()
        for neighbor in possible[current]-reached:reached.add(neighbor);stack.append(neighbor)
    for n in nodes:
        if n['recommended_partition']=='heldout_candidate_not_authorized' and n['homology_component_id'] in reached:
            raise ValueError('Heldout reaches exposure through unresolved domain version')
    return {'nodes':len(nodes),'edges':len(edges),'homology_components':len(components(index,edges)),
        'dependency_groups':len(components(index,edges,True)),
        'public_heldout_candidate_nodes':sum(n['recommended_partition']=='heldout_candidate_not_authorized' and n.get('record_kind')!='anonymous_external_partition_constraint' for n in nodes),
        'external_heldout_constraint_nodes':sum(n['recommended_partition']=='heldout_candidate_not_authorized' and n.get('record_kind')=='anonymous_external_partition_constraint' for n in nodes),
        'heldout_exposure_paths':0,'version_constraints':len(version_constraints),
        'scope':'Published constraints and reported historical exposure only'}


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);args=p.parse_args();root=args.directory.resolve()
    lock=json.loads((root/'public_split.lock.json').read_text(encoding='utf8'))
    for name,digest in lock['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Unsafe lock path')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Checksum mismatch: '+name)
    def rows(name):return [json.loads(s) for s in (root/name).read_text(encoding='utf8').splitlines() if s]
    result=verify_records(rows('members.jsonl')+rows('external_constraints.jsonl'),rows('edges.jsonl'),rows('version_constraints.jsonl'))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
