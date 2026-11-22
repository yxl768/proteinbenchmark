"""Apply the published assembly-1 measurement to every annotated assembly containing the target."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.week2_pocket import read_atoms
from evaluation.pocket_access_20261109 import DEFAULT as MONOMER, PILOT, endpoint_access
from evaluation.pocket_assembly_20261109 import DEFAULT as FIRST, polymer_atoms


PLAN=ROOT/'experiments/contact_paper_20261109/target_assemblies_protocol.json'
DEFAULT=ROOT/'review/contact_paper_20261109/target_assemblies'


def select_assembly(source, selected, temporary):
    """Construct an assembly-1 CIF view for the frozen measurement tool. Atom and operator tables are untouched."""
    doc=gemmi.cif.read_file(str(source))
    block=doc.sole_block()
    for tag in ('_pdbx_struct_assembly.id','_pdbx_struct_assembly_gen.assembly_id',
                '_pdbx_struct_assembly_prop.biol_id','_pdbx_struct_assembly_auth_evidence.assembly_id'):
        column=block.find_values(tag)
        for i,value in enumerate(column):
            if value==selected:
                column[i]='1'
            elif value=='1':
                column[i]='original_assembly_one'
    doc.write_file(str(temporary))


def run(out, source=MONOMER, first=FIRST):
    entries={r['pair_id']:r for r in read_jsonl(PILOT)}
    prior={r['pair_id']:r for r in read_jsonl(first/'pairs.jsonl')}
    primary={r['pair_id']:r for r in read_jsonl(source/'measurements.jsonl')
             if (r['spacing_A'],r['probe_A'],r['alignment'])==(.5,1.4,'local')}
    results=[]
    with TemporaryDirectory() as temp:
        view=Path(temp)/'chosen_assembly.cif'
        for p in read_jsonl(source/'pairs.jsonl'):
            if p['status']!='measured':
                continue
            pid=p['pair_id']
            states={}
            for side in ('apo','holo'):
                s=p[side+'_state']
                file=ROOT/p['sources'][s]['path']
                if sha256(file)!=p['sources'][s]['sha256']:
                    raise ValueError('Original CIF hash differs')
                entity=entries[pid]['metadata_'+s]['label_chain']
                reference=read_atoms(file,entity,entries[pid]['sequence_length'])['atoms']
                structure=gemmi.read_structure(str(file))
                measured={}
                for assembly in structure.assemblies:
                    generators=[g for g in assembly.generators if entity in g.subchains]
                    if not generators:
                        continue
                    ops=[op.name for g in generators for op in g.operators]
                    if assembly.name!='1':
                        select_assembly(file,assembly.name,view)
                    try:
                        xyz,radii,chains=polymer_atoms(file if assembly.name=='1' else view,reference)
                    except ValueError as exc:
                        measured[assembly.name]=dict(reason=str(exc),operators=ops)
                        continue
                    if side=='apo':
                        fit=p['fits']['local']
                        xyz=xyz@np.asarray(fit['rotation'])+np.asarray(fit['translation'])
                    measurement=endpoint_access(xyz,radii,np.asarray(p['ligand']['coordinates']),.5,1.4,True)
                    indices=measurement['reachable']
                    if not set(indices)<=set(primary[pid][side]['reachable']):
                        raise ValueError('Assembly added a reachable endpoint')
                    if assembly.name=='1' and indices!=prior[pid]['measurements'][side]['reachable']:
                        raise ValueError('Assembly 1 replication differs')
                    measured[assembly.name]=dict(operators=ops,reachable=indices,count=len(indices),chains=chains,
                                                  polymer_atoms=len(xyz))
                states[side]=dict(deposited=p['sources'][s],target_label_chain=entity,assemblies=measured)
            counts={s:[r['count'] for r in v['assemblies'].values() if 'count' in r] for s,v in states.items()}
            contrasts=[b-a for a in counts['apo'] for b in counts['holo']]
            results.append(dict(pair_id=pid,ligand=p['ligand']['component'],source_group=p['source_group'],
                                targets=len(p['ligand']['atoms']),states=states,combinations=len(contrasts),
                                delta_range=[min(contrasts),max(contrasts)] if contrasts else None))
            print(pid,counts,flush=True)
    write_jsonl(out/'pairs.jsonl',results)
    dump(out/'summary.json',dict(pairs=len(results),paired_supported=sum(bool(r['combinations']) for r in results),
          protocol_sha256=sha256(PLAN),code_sha256=sha256(__file__),assembly_method_sha256=sha256(Path(__file__).with_name('pocket_assembly_20261109.py')),
          pairs_sha256=sha256(out/'pairs.jsonl'),strict_open_closed_labels=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    run(p.parse_args().output)
