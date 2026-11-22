"""Re-measure the same source-ligand endpoints with all polymers in biological assembly 1."""
import argparse
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.week2_pocket import RADII, read_atoms
from evaluation.pocket_access_20261109 import DEFAULT as MONOMER, PILOT, endpoint_access

PROTOCOL = ROOT/'experiments/contact_paper_20261109/assembly_access_protocol.json'
DEFAULT = ROOT/'review/contact_paper_20261109/assembly_access'


def polymer_atoms(path,ref):
    st=gemmi.read_structure(str(path))
    if len(st)!=1 or '1' not in {a.name for a in st.assemblies}:
        raise ValueError('No unique model and assembly 1')
    st.transform_to_assembly('1',gemmi.HowToNameCopiedChain.AddNumber,merge_dist=0.)
    xyz,el,chains=[],[],{}
    for chain in st[0]:
        counts=Counter()
        for residue in chain:
            if residue.entity_type!=gemmi.EntityType.Polymer:
                continue
            for atom in residue:
                e=atom.element.name.upper()
                if e in ('H','D'):
                    continue
                xyz.append([atom.pos.x,atom.pos.y,atom.pos.z])
                el.append(e)
                counts[e]+=1
        if counts:
            chains[chain.name]=dict(counts)
    xyz=np.asarray(xyz)
    el=np.asarray(el)
    available={**RADII,'P':1.8}
    unknown=set(el)-set(available)
    if unknown:
        raise ValueError('Unhandled polymer elements '+','.join(sorted(unknown)))
    for element in set(e for _,e in ref):
        reference=np.array([p for p,e in ref if e==element])
        if element not in el or cKDTree(xyz[el==element]).query(reference)[0].max()>1e-4:
            raise ValueError('Assembly does not contain every target obstacle in the declared frame')
    return xyz,np.asarray([available[e] for e in el]),chains


def run(out,source):
    rows=read_jsonl(source/'pairs.jsonl')
    priors={r['pair_id']:r for r in read_jsonl(source/'measurements.jsonl') if
            (r['alignment'],r['spacing_A'],r['probe_A'])==('local',.5,1.4)}
    entries={r['pair_id']:r for r in read_jsonl(PILOT)}
    results=[]
    for p in rows:
        if p['status']!='measured':
            continue
        pid=p['pair_id']
        entry=entries[pid]
        result=dict(pair_id=pid,ligand=p['ligand']['component'],targets=len(p['ligand']['atoms']),measurements={})
        for label in ('apo','holo'):
            s=p[label+'_state']
            f=ROOT/p['sources'][s]['path']
            if sha256(f)!=p['sources'][s]['sha256']:
                raise ValueError('Changed source')
            ref=read_atoms(f,entry['metadata_'+s]['label_chain'],entry['sequence_length'])['atoms']
            try:
                xyz,radii,chains=polymer_atoms(f,ref)
            except ValueError as exc:
                result['measurements'][label]=dict(reason=str(exc))
                continue
            if label=='apo':
                fit=p['fits']['local']
                xyz=xyz@np.asarray(fit['rotation'])+np.asarray(fit['translation'])
            metrics=endpoint_access(xyz,radii,np.asarray(p['ligand']['coordinates']),.5,1.4,True)
            old=priors[pid][label]
            if set(metrics['reachable'])-set(old['reachable']):
                raise ValueError('Adding obstacles created a path')
            result['measurements'][label]=dict(pdb=f.stem,chains=chains,assembly_polymer_atoms=len(xyz),
                        monomer_atoms=len(ref),reachable=metrics['reachable'],mono_reachable=old['reachable'],
                        locally_clear=metrics['locally_clear'],removed_endpoints=sorted(set(old['reachable'])-set(metrics['reachable'])))
        result['paired_supported']=all('reachable' in v for v in result['measurements'].values())
        results.append(result)
        print(pid,result['paired_supported'],flush=True)
    write_jsonl(out/'pairs.jsonl',results)
    dump(out/'summary.json',dict(eligible_monomers=len(results),paired_supported=sum(r['paired_supported'] for r in results),
         protocol_sha256=sha256(PROTOCOL),source_monomer_sha256=sha256(source/'pairs.jsonl'),code_sha256=sha256(__file__),
         results_sha256=sha256(out/'pairs.jsonl'),open_closed_labels=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--source',type=Path,default=MONOMER)
    a=p.parse_args()
    run(a.output,a.source)
