"""CPU development-site screening. Never promotes site proxies to biological labels."""
from __future__ import annotations
import math
from collections import Counter, deque
import numpy as np
import gemmi
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB import Atom, Chain, Model, Residue, Structure
from Bio.PDB.SASA import ShrakeRupley
from .geometry import column, read_chain
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

SIDE = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
    ['CB','CB CG CD NE CZ NH1 NH2','CB CG ND2 OD1','CB CG OD1 OD2','CB SG','CB CG CD NE2 OE1',
     'CB CG CD OE1 OE2','','CB CG ND1 CD2 CE1 NE2','CB CG1 CG2 CD1','CB CG CD1 CD2',
     'CB CG CD CE NZ','CB CG SD CE','CB CG CD1 CD2 CE1 CE2 CZ','CB CG CD','CB OG','CB OG1 CG2',
     'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2','CB CG CD1 CD2 CE1 CE2 CZ OH','CB CG1 CG2']))
RADII = {'C':1.70,'N':1.55,'O':1.52,'S':1.80}

def atom_inventory(path, label):
    doc=MMCIF2Dict(str(path)); n=len(column(doc,'_atom_site.id'))
    fields=[column(doc,k,n) for k in ('_atom_site.label_asym_id','_atom_site.label_seq_id',
        '_atom_site.label_atom_id','_atom_site.label_comp_id','_atom_site.label_alt_id',
        '_atom_site.pdbx_PDB_model_num','_atom_site.occupancy','_atom_site.type_symbol',
        '_atom_site.Cartn_x','_atom_site.Cartn_y','_atom_site.Cartn_z')]
    atoms={}; names={}; bad=set()
    for chain,pos,atom,mon,alt,model,occ,element,x,y,z in zip(*fields):
        if chain!=label or not pos.isdigit() or model!='1' or element in ('H','D'): continue
        p=int(pos); names[p]=mon; key=(p,atom)
        if alt not in ('.','?') or float(occ)<1 or key in atoms: bad.add(p)
        if float(occ)<=0: continue
        xyz=np.array([float(x),float(y),float(z)])
        if not np.all(np.isfinite(xyz)): raise ValueError('Nonfinite atom')
        atoms[key]=(xyz,element)
    complete={p for p,mon in names.items() if mon in SIDE and p not in bad and
              set(('N CA C O '+SIDE[mon]).split()) <= {a for q,a in atoms if q==p}}
    return atoms,complete

def fit_transform(reference,moving):
    ac,bc=reference.mean(0),moving.mean(0)
    u,_,vt=np.linalg.svd((moving-bc).T@(reference-ac)); sign=np.eye(3)
    sign[-1,-1]=np.linalg.det(u@vt); rot=u@sign@vt
    return rot, ac-bc@rot

def site_positions(entry,mapping):
    """Map source author residue IDs incl. insertion codes; preserve display-state swap."""
    source=entry['source_candidate']; result=[]
    for state in ('A','B'):
        upstream=('B' if state=='A' else 'A') if entry['display_states_swapped'] else state
        positions=[]
        for token in source['upstream_site_'+upstream]:
            chain,auth=token.rsplit('_',1)
            matches=[int(p) for p,v in mapping[state].items() if v['auth_chain']==chain and
                     str(v['auth_seq_id'])+('' if v['insertion_code'] in ('.','?') else v['insertion_code'])==auth]
            if len(matches)!=1: raise ValueError('Source site residue unavailable or ambiguous: '+token)
            positions.append(matches[0])
        result.append(sorted(set(positions)))
    if result[0]!=result[1] or len(result[0])<2: raise ValueError('Sites do not map to identical full-sequence positions')
    return result[0]

def empty_mask(points,atoms,probe):
    free=np.ones(len(points),dtype=bool)
    for xyz,element in atoms:
        if element not in RADII: raise ValueError('Unsupported obstacle element '+element)
        free &= np.sum((points-xyz)**2,axis=1) >= (RADII[element]+probe)**2
    return free

def roi_grid(atoms,center,radius=6.,spacing=1.,probe=1.4):
    """Fixed spherical ROI free volume and center-to-boundary connectivity, not pocket volume."""
    if radius<=0 or spacing<=0 or probe<0 or not np.all(np.isfinite([radius,spacing,probe])):
        raise ValueError('Invalid ROI parameters')
    extent=int(math.floor(radius/spacing)); indexes=np.array([(i,j,k) for i in range(-extent,extent+1)
        for j in range(-extent,extent+1) for k in range(-extent,extent+1) if spacing**2*(i*i+j*j+k*k)<=radius**2])
    points=center+indexes*spacing; free=empty_mask(points,atoms,probe)
    domain={tuple(i):n for n,i in enumerate(indexes)}; seed=domain[(0,0,0)]; visited=set(); queue=deque()
    if free[seed]: visited.add(seed); queue.append(seed)
    reached=False
    while queue:
        n=queue.popleft()
        for axis in range(3):
            for direction in (-1,1):
                nxt=indexes[n].copy(); nxt[axis]+=direction; key=tuple(nxt)
                if key not in domain: reached=True; continue
                m=domain[key]
                if free[m] and m not in visited: visited.add(m); queue.append(m)
    return {'free_volume_angstrom3':float(free.sum()*spacing**3),'grid_points':len(points),
            'center_is_free':bool(free[seed]),'center_component_volume_angstrom3':len(visited)*spacing**3,
            'center_connected_to_ROI_boundary':reached,'spacing_angstrom':spacing,'probe_radius_angstrom':probe}

def roi_mc(atoms,center,radius=6.,probe=1.4,n=20000):
    rng=np.random.default_rng(20261008); points=rng.uniform(-radius,radius,(n,3))
    points=points[(points**2).sum(1)<=radius**2]+center
    f=empty_mask(points,atoms,probe).mean(); volume=4*math.pi*radius**3/3
    return {'free_volume_angstrom3':float(f*volume),'sample_points':len(points),
            'sampling_standard_error_angstrom3':float(volume*math.sqrt(f*(1-f)/len(points))),'seed':20261008}

def screen_site(entry):
    norm=load(ROOT/'structures/normalized'/f"{entry['pair_id']}.json")
    mapping=load(ROOT/'mapping'/f"{entry['pair_id']}.json"); positions=site_positions(entry,mapping)
    ca={s:{p:np.array(norm['coordinates_'+s][str(p)]) for p in norm['positions']} for s in ('A','B')}
    # This rule uses annotation order/sequence only, never maximum observed movement.
    gate=[positions[0],positions[-1]]
    values={s:float(np.linalg.norm(ca[s][gate[0]]-ca[s][gate[1]])) for s in ('A','B')}
    result={'pair_id':entry['pair_id'],'site_positions':positions,'site_source':'CryptoBench independent pocket annotation',
        'gate_definition':{'positions':gate,'atom':'CA','rule':'first/last mapped site sequence positions; development proxy, NOT annotated entrance'},
        'gate_distances_angstrom':values,'gate_delta_B_minus_A_angstrom':values['B']-values['A'],
        'gate_status':'geometry_computed; entrance interpretation needs expert annotation'}
    inventories={s:atom_inventory(ROOT/entry['raw_'+s],entry['metadata_'+s]['label_chain']) for s in ('A','B')}
    anchors=[p for p in norm['positions'] if p not in positions]
    if len(anchors)<3: raise ValueError('Insufficient non-site alignment anchors')
    rot,trans=fit_transform(np.stack([ca['A'][p] for p in anchors]),np.stack([ca['B'][p] for p in anchors]))
    aligned={'A':inventories['A'][0],'B':{k:(xyz@rot+trans,e) for k,(xyz,e) in inventories['B'][0].items()}}
    center=np.stack([ca['A'][p] for p in positions]).mean(0)
    # All residues capable of obstructing ROI in either state must have full heavy atoms in both.
    local=set(positions)
    for atoms in aligned.values(): local.update(p for (p,a),(xyz,e) in atoms.items() if np.linalg.norm(xyz-center)<=10.)
    missing=sorted(local-(inventories['A'][1]&inventories['B'][1]))
    result['ROI_definition']={'reference_state':'A','center_angstrom':center.tolist(),'radius_angstrom':6.,
        'alignment':'proper global non-site common-CA Kabsch; identical transform applied to all B atoms',
        'obstacles':'target monomer heavy atoms only; ligands/other chains excluded equally',
        'missing_or_ambiguous_local_residues':missing,'local_residues':sorted(local)}
    if missing:
        result['pocket_status']='excluded: incomplete/alternate/partial-occupancy local heavy atoms'; return result
    filtered={s:[v for v in atoms.values() if np.linalg.norm(v[0]-center)<=10.] for s,atoms in aligned.items()}
    result['ROI_measurements']={s:{'grid_1A':roi_grid(a,center),'grid_075A':roi_grid(a,center,spacing=.75),
                                'Monte_Carlo':roi_mc(a,center)} for s,a in filtered.items()}
    result['ROI_deltas_B_minus_A']={m:result['ROI_measurements']['B'][m]['free_volume_angstrom3']-
                                    result['ROI_measurements']['A'][m]['free_volume_angstrom3'] for m in ('grid_1A','grid_075A','Monte_Carlo')}
    result['pocket_status']='fixed-ROI free-space diagnostic computed; NOT validated cavity/entrance label; fpocket/site review pending'
    return result

def sasa(points,probe=1.4,n_points=200):
    structure=Structure.Structure('synthetic_geometry'); model=Model.Model(0); structure.add(model)
    chain=Chain.Chain('A'); model.add(chain)
    for i,(xyz,element) in enumerate(points,1):
        residue=Residue.Residue((' ',i,' '),'GLY',''); chain.add(residue)
        residue.add(Atom.Atom('X',np.array(xyz),0.,1.,' ',' X  ',i,element=element))
    ShrakeRupley(probe_radius=probe,n_points=n_points,radii_dict=RADII).compute(structure,level='S')
    return float(structure.sasa)

def interface_metrics(a,b,cutoff=5.):
    contacts=set()
    for (p,atom),(xyz,e) in a.items():
        for (q,other),(uv,f) in b.items():
            if np.linalg.norm(xyz-uv)<cutoff: contacts.add((p,q))
    aa,bb=list(a.values()),list(b.values())
    sa,sb,sab=sasa(aa),sasa(bb),sasa(aa+bb)
    return {'heavy_atom_contact_residue_pairs':len(contacts),'contacts':sorted(contacts),'cutoff_angstrom':cutoff,
            'SASA_A_angstrom2':sa,'SASA_B_angstrom2':sb,'SASA_AB_angstrom2':sab,
            'total_buried_area_angstrom2':sa+sb-sab,'area_convention':'SASA(A)+SASA(B)-SASA(AB), NOT divided by 2',
            'surface_method':'Biopython ShrakeRupley, probe 1.4A, 200 points per atom'}

def screen_interfaces(entry):
    assembly_ids={s:entry['metadata_'+s]['reference'].get('assembly') for s in ('A','B')}
    if not all(assembly_ids.values()): return {'pair_id':entry['pair_id'],'status':'no explicit matched assembly references'}
    states={}; inventories={}; targets={}; signatures={}
    for s in ('A','B'):
        path=ROOT/entry['raw_'+s]; structure=gemmi.read_structure(str(path))
        doc=MMCIF2Dict(str(path)); chains={}
        for chain in structure[0]:
            try: chains[chain.name]=read_chain(path,{'kind':'auth','chain':chain.name})
            except ValueError: continue
        structure.transform_to_assembly(str(assembly_ids[s]),gemmi.HowToNameCopiedChain.AddNumber)
        selected={}; target=entry['metadata_'+s]['reference']['chain']; targets[s]=target
        for chain in structure[0]:
            origins=[name for name in chains if chain.name.startswith(name) and chain.name[len(name):].isdigit()]
            if len(origins)!=1: raise ValueError('Ambiguous assembly chain origin')
            origin=origins[0]; parsed=chains[origin]
            atoms,complete=atom_inventory(path,parsed['metadata']['label_chain'])
            # Require whole chain complete for surface area; do not intersect away missing side chains.
            if complete!=set(range(1,len(parsed['sequence'])+1)): raise ValueError('Assembly chain incomplete heavy atoms')
            auth_map={(v['auth_seq_id'], '' if v['insertion_code'] in ('.','?') else v['insertion_code']):p for p,v in parsed['mapping'].items()}
            transformed={}
            for residue in chain:
                key=(str(residue.seqid.num),residue.seqid.icode.strip())
                if key not in auth_map: continue
                for atom in residue:
                    pair=(auth_map[key],atom.name)
                    if pair in atoms: transformed[pair]=(np.array([atom.pos.x,atom.pos.y,atom.pos.z]),atom.element.name)
            if set(transformed)!=set(atoms): raise ValueError('Assembly atom mapping mismatch')
            selected[chain.name]={'sequence':parsed['sequence'],'atoms':transformed}
        if target not in selected: raise ValueError('Target absent in assembly')
        states[s]=selected; signatures[s]=Counter(v['sequence'] for v in selected.values())
    if signatures['A']!=signatures['B']: raise ValueError('Assembly sequence/stoichiometry mismatch')
    if any(n>1 for n in signatures['A'].values()): raise ValueError('Equivalent-chain mapping ambiguous; requires expert mapping')
    target_seq=states['A'][targets['A']]['sequence']
    if target_seq!=states['B'][targets['B']]['sequence']: raise ValueError('Target sequence mismatch')
    for sequence in signatures['A']:
        matched=[next(v['atoms'] for v in states[s].values() if v['sequence']==sequence) for s in ('A','B')]
        if set(matched[0])!=set(matched[1]): raise ValueError('Partner atom identities differ between states')
    partners=sorted(set(signatures['A'])-{target_seq}); results=[]
    for sequence in partners:
        values={}
        for s in ('A','B'):
            partner=next(v for v in states[s].values() if v['sequence']==sequence)
            values[s]=interface_metrics(states[s][targets[s]]['atoms'],partner['atoms'])
        results.append({'partner_sequence':sequence,'states':values,'BSA_delta_B_minus_A_angstrom2':
                       values['B']['total_buried_area_angstrom2']-values['A']['total_buried_area_angstrom2']})
    return {'pair_id':entry['pair_id'],'assembly_ids':assembly_ids,'partners':results,
            'status':'matched unique partners measured; biological-interface review pending' if partners else 'monomer: no partner'}

def main():
    output=ROOT/'experiments/geometry_extension_dev_v1'
    if (output/'results.lock.json').exists(): raise SystemExit('Immutable development geometry run already exists')
    entries=read_jsonl(ROOT/'data_manifest/pilot_manifest.jsonl'); sites=[]; interfaces=[]
    for entry in entries:
        for s in ('A','B'):
            if sha256(ROOT/entry['raw_'+s])!=entry['raw_sha256_'+s]: raise ValueError('Raw source changed')
        if entry['source']=='CryptoBench':
            try: sites.append(screen_site(entry))
            except ValueError as error: sites.append({'pair_id':entry['pair_id'],'status':'excluded','reason':str(error)})
        try: interfaces.append(screen_interfaces(entry))
        except ValueError as error: interfaces.append({'pair_id':entry['pair_id'],'status':'excluded','reason':str(error)})
        print(entry['pair_id'],flush=True)
    write_jsonl(output/'site_results.jsonl',sites); write_jsonl(output/'interface_results.jsonl',interfaces)
    summary={'created_at_utc':stamp(),'scope':'original pilot development only, no held-out samples or model predictions',
        'source_manifest_sha256':sha256(ROOT/'data_manifest/pilot_manifest.jsonl'),
        'site_candidates':len(sites),'gate_geometry_computed':sum('gate_distances_angstrom' in r for r in sites),
        'fixed_ROI_diagnostics_computed':sum('ROI_measurements' in r for r in sites),
        'interfaces_status_counts':dict(Counter(r['status'] for r in interfaces)),
        'interface_exclusion_reasons':dict(Counter(r.get('reason','') for r in interfaces if r['status']=='excluded')),
        'biological_gate_pocket_interface_labels_approved':0,'GPU_hours':0,
        'limitations':'Annotation-derived gate proxies are not entrance labels; spherical monomer ROI free volume is not fpocket cavity volume or affinity. Strict interface completeness excludes rather than fabricates missing atoms.'}
    dump(output/'summary.json',summary)
    dump(output/'results.lock.json',{'created_at_utc':stamp(),'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})
    print(summary)

if __name__=='__main__': main()
