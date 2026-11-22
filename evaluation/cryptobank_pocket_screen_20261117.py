"""Select experimental CryptoBank candidates and apply the existing family-blind pocket protocol."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import islice
import json
import re
import subprocess

from Bio import SeqIO
import numpy as np
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import cryptobank_safe_columns_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry

EXP = ROOT / 'experiments/cryptobank_pocket_20261117'
OUT = ROOT / 'review/cryptobank_pocket_20261117'
PARENT = ROOT / 'experiments/pocket_other_chains_20261117'

def numeric(node, path):
    assert node.kind.endswith('._frombuffer')
    buf, dtype, shape, order = node.args
    assert isinstance(buf, source.Buffer) and dtype.args[0] in {'b1','i1','i2','i4','i8','u1','u2','u4','f4','f8'}
    dt = np.dtype(dtype.args[0]).newbyteorder(dtype.state[1])
    assert int(np.prod(shape)) * dt.itemsize == buf.size
    return np.memmap(path, mode='r', shape=shape, dtype=dt, offset=buf.offset, order=order)

def external_columns(requested=None):
    path, blocks, axes = source.run()
    columns = axes[0].args[1]['data'].state[4]
    count = axes[1].args[1]['stop']
    if requested is None:
        requested = {'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','crypticity'}
    found = {}
    for block in blocks:
        data, placement = block.args[:2]
        indices = list(range(*placement.args)) if placement.kind == 'builtins.slice' else numeric(placement, path)
        for local_index, col_index in enumerate(indices):
            name = columns[col_index]
            if name not in requested:
                continue
            if data.kind.endswith('NDArrayBacked'):
                dtype, codes, _ = data.state
                categories = dtype.state['categories'].args[1]['data']
                if categories.kind.endswith('NDArrayBacked'):
                    categories = categories.state[1]
                levels = categories.state[4]
                assert all(isinstance(v,str) for v in levels)
                values = numeric(codes, path)
                assert values.min() >= -1 and values.max() < len(levels)
                found[name] = (levels, values)
            elif data.kind.endswith(('.BooleanArray','.IntegerArray','.FloatingArray')):
                found[name] = (None, np.ma.array(numeric(data.state['_data'],path), mask=numeric(data.state['_mask'],path), copy=False))
            elif data.kind.endswith('._frombuffer'):
                values = numeric(data,path)
                found[name] = (None, values[local_index] if values.ndim==2 else values)
            else:
                raise ValueError('Unsupported field encoding for '+name+' '+data.kind)
    assert set(found)==requested and all(len(v[1])==count for v in found.values())
    return count,found

def metadata():
    entries, hashes = {}, {}
    for path in sorted((original.RES/'metadata').glob('*.json')):
        if path.name.endswith('.source.json'):
            continue
        entries.update({entry['rcsb_id']:entry for entry in load(path)['data']['entries'] if entry})
        hashes[path.relative_to(ROOT).as_posix()] = sha256(path)
    return entries,hashes

def sequence(entity):
    return ''.join(entity['entity_poly']['pdbx_seq_one_letter_code_can'].split())

def registry(entries):
    result = load(PARENT/'exclusion_registry.json')
    seqs = {str(r.seq) for r in SeqIO.parse(str(PARENT/'excluded_sequences.fasta'),'fasta')}
    addition = read_jsonl(ROOT/'review/native_pool_extension_20261117/eligible_cases.jsonl')
    names = {'CATH':set(result['CATH']), 'Pfam':set(result['Pfam']), 'PDB':set(result['PDB'])}
    for case in addition:
        for state in case['states'].values():
            pdb = (ROOT/state['source_path']).stem.upper()
            annotation = load(ROOT/'resources/native_pool_extension_20261117/annotations'/(pdb+'.json'))[pdb.lower()]
            names['CATH'].update(annotation.get('CATH',{}))
            names['Pfam'].update(annotation.get('Pfam',{}))
            names['PDB'].add(pdb)
            seqs.update(c['sequence'] for c in state['chains'])
    for pdb in names['PDB'] & entries.keys():
        seqs.update(sequence(e) for e in entries[pdb]['polymer_entities'] or [] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein')
    result.update({k:sorted(v) for k,v in names.items()})
    result['additional_coverage']='Fourth native family and archived partner sequences from all known exposed PDBs.'
    family.freeze(EXP/'exclusion_registry.json',result)
    fasta=EXP/'excluded_sequences.fasta'
    body=''.join('>'+original.digest(s)+'\n'+s+'\n' for s in sorted(seqs))
    if fasta.exists():
        assert fasta.read_text()==body
    else:
        fasta.write_text(body,encoding='ascii')
    return names,seqs

def prepare():
    entries,hashes=metadata()
    names,seen_sequences=registry(entries)
    parents = [ROOT/'experiments'/p/'candidates.json' for p in ('md_reaudit_20261114/apobind','md_reaudit_20261114/apobind_expansion','pocket_family_blind_20261115','pocket_blind_remainder_20261116','pocket_other_chains_20261117')]
    seen_keys={r['physical_sampling_sha256'] for p in parents for r in load(p)}
    protocol=dict(source_record='https://zenodo.org/records/19099155',dataset=load(source.RES/'data_receipt.json'),metadata_sha256=hashes,
        selection='All author-flagged cryptic experimental apo/holo rows with both original entries in the archived RCSB metadata. Require a distinct PDB, exact matched original author chains/whole target sequence, approved source taxonomies, nonbuffer CCD ligand present in holo. Exclude prior specifications and exposed families. Stratify by UniProt, take up to 12 lowest SHA specifications per key, then round-robin SHA order for at most 256. All selection precedes new coordinate scoring.',
        independence='All historical benchmark members including E6 and exposed pocket/native/aperture families. Full target and long partners must pass frozen CATH/Pfam and MMseqs rules. Unknown independences are excluded.',
        labels='The source crypticity flag is an enrichment filter. Only original experimental coordinates plus the previously frozen all-atom pocket geometry can supply study labels.',
        previous_candidate_hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in parents},exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),
        excluded_sequences_sha256=sha256(EXP/'excluded_sequences.fasta'),strict_screen_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),resource_limits=load(PARENT/'protocol.json')['resource_limits'])
    family.freeze(EXP/'protocol.json',protocol)
    total,col=external_columns()
    truth=np.ma.filled(col['crypticity'][1],False).astype(bool)
    experimental=~np.ma.filled(col['alphafold'][1],True).astype(bool)
    use=truth & experimental
    counters=dict(source_rows=total,source_cryptic=sum_count(truth),source_cryptic_experimental=sum_count(use))
    for name in ('rcsb_id','rcsb_id_apo'):
        levels,codes=col[name]
        keep=np.array([s.upper() in entries and bool(re.fullmatch('[0-9][A-Za-z0-9]{3}',s)) for s in levels]+[False])
        use &= keep[codes]
    counters['both_PDBs_in_archived_metadata']=sum_count(use)
    counts=Counter(); spec_by_key={}; ledger=[]
    def get(name,index):
        levels,codes=col[name];i=int(codes[index]);return levels[i] if i>=0 else ''
    for i in np.flatnonzero(use):
        holo,apo=[get(k,i).upper() for k in ('rcsb_id','rcsb_id_apo')]
        hc,ac,lig=[get(k,i) for k in ('auth_asym_id','auth_asym_id_apo','ligandId')]
        key=original.digest('|'.join((apo,holo,ac,hc,lig)))
        if key in spec_by_key:counts['duplicate_external_row']+=1;continue
        if apo==holo or key in seen_keys or lig in original.BUFFERS or not lig:
            counts['same_entry_previously_screened_or_buffer']+=1;continue
        if apo in names['PDB'] or holo in names['PDB']:counts['prior_PDB']+=1;continue
        entities=[]
        for pdb,ch in [(holo,hc),(apo,ac)]:
            hit=[e for e in entries[pdb]['polymer_entities'] or [] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein' and ch in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            if len(hit)==1:entities.append(hit[0])
        if len(entities)!=2:counts['unresolved_author_chain_in_RCSB']+=1;continue
        re_,te=entities
        seq=sequence(re_)
        if seq!=sequence(te) or not 30<=len(seq)<=800:counts['sequence_or_length']+=1;continue
        tax=[{v['ncbi_taxonomy_id'] for v in e.get('rcsb_entity_source_organism') or []} for e in entities]
        if not all(tx and tx<=original.TAXA for tx in tax):counts['source_taxon']+=1;continue
        if lig not in {v['pdbx_entity_nonpoly']['comp_id'] for v in entries[holo].get('nonpolymer_entities') or []}:counts['ligand_not_in_deposit']+=1;continue
        pf={v['rcsb_pfam_accession'] for e in entities for v in e.get('pfams') or []}
        if pf & names['Pfam'] or seq in seen_sequences:counts['prior_Pfam_or_sequence']+=1;continue
        rc,tc=[e['rcsb_polymer_entity_container_identifiers'] for e in entities]
        uid='|'.join(sorted(rc.get('uniprot_ids') or ['entry_'+holo+'_'+rc['entity_id']]))
        spec_by_key[key]=dict(apo=apo,holo=holo,apo_chain=ac,holo_chain=hc,reference_entity=rc['entity_id'],target_entity=tc['entity_id'],ligand=lig,sequence=seq,source_sequence_length=len(seq),source_taxonomy_ids=sorted(set.union(*tax)),source_pfams=sorted(pf),uniprot_id=uid,title=re_['rcsb_polymer_entity']['pdbx_description'],physical_sampling_sha256=key,family_prescreen='eligible_metadata',external_source_row=int(i),source='CryptoBank 19099155 and original RCSB')
        counts['eligible_distinct_specification']+=1
    by_uid=defaultdict(list)
    for row in sorted(spec_by_key.values(),key=lambda r:r['physical_sampling_sha256']):by_uid[row['uniprot_id']].append(row)
    selected=[]
    for depth in range(12):
        for uid in sorted(by_uid,key=original.digest):
            if len(by_uid[uid])>depth and len(selected)<256:selected.append(by_uid[uid][depth])
    family.freeze(EXP/'candidates.json',selected)
    write_jsonl(OUT/'eligible_metadata_pool.jsonl',sorted(spec_by_key.values(),key=lambda r:r['physical_sampling_sha256']))
    report=dict(**counters,metadata_entries=len(entries),row_filters=dict(counts),eligible_specifications=len(spec_by_key),selected=len(selected),sampling_keys=len(by_uid),unique_selected_PDB_pairs=len({(r['apo'],r['holo']) for r in selected}))
    dump(OUT/'selection.json',report);print(json.dumps(report),flush=True)

def sum_count(mask):
    return int(np.count_nonzero(mask))

def partner_check(rows,entries):
    ids_by_case={};seqs={}
    for row in rows:
        codes=set()
        for pdb,ch in [(row['apo'],row['apo_chain']),(row['holo'],row['holo_chain'])]:
            for entity in entries[pdb]['polymer_entities'] or []:
                if entity['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
                seq=sequence(entity)
                if len(seq)<80 and ch not in entity['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:continue
                key=original.digest(seq);seqs[key]=seq;codes.add(key)
        ids_by_case[row['physical_sampling_sha256']]=codes
    hits=set()
    if seqs:
        fasta=OUT/'target_and_partner_sequences.fasta';fasta.write_text(''.join('>'+k+'\n'+v+'\n' for k,v in sorted(seqs.items())),encoding='ascii')
        tsv=OUT/'partner_vs_excluded.tsv'
        cmd=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(fasta),str(EXP/'excluded_sequences.fasta'),str(tsv),str(OUT/'partner_mmseqs_work'),'--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        if not tsv.exists():
            with (OUT/'partner_mmseqs.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        for line in tsv.read_text().splitlines():
            query,_,identity,n,qcov,tcov,*_=line.split('\t')
            if (float(identity)>=30 and min(float(qcov),float(tcov))>=.8) or (float(identity)>=40 and int(n)>=80):hits.add(query)
    kept=[r for r in rows if not ids_by_case[r['physical_sampling_sha256']] & hits]
    family.freeze(EXP/'partner_qualified_candidates.json',kept)
    dump(OUT/'partner_check.json',dict(guarded_specs=len(rows),sequences=len(seqs),passed=len(kept),homologous_sequences=sorted(hits)))
    return kept

def compute(spec):
    geometry.EXP=EXP;geometry.OUT=OUT
    return geometry.compute(spec)

def screen():
    family.EXP=geometry.EXP=EXP;family.OUT=geometry.OUT=OUT
    family.family_audit();geometry.qualify()
    specs=partner_check(load(EXP/'qualified_candidates.json'),metadata()[0])
    assert sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py')==load(EXP/'protocol.json')['strict_screen_sha256']
    ids=sorted({r[k] for r in specs for k in ('apo','holo')})
    def download(pdb):
        try:original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',original.RAW/(pdb+'.cif'));return None
        except Exception as exc:return [pdb,str(exc)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        errs=[err for err in pool.map(download,ids) if err]
    rows=[];measures=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(compute,specs):
            r=result['row'];r['source']='Experimental PDB pair selected using CryptoBank 19099155'
            rows.append(r);measures.extend(dict(m,candidate_id=r['candidate']['physical_sampling_sha256']) for m in result['measurements'])
    write_jsonl(OUT/'geometry_cases.jsonl',rows);write_jsonl(OUT/'geometry_sensitivity.jsonl',measures)
    positives=[r for r in rows if r['classification']!='evidence_insufficient']
    summary=dict(selection=load(OUT/'selection.json'),fully_qualified_specs=len(rows),domain_sets=sorted({r['conservative_family'] for r in specs}),positive_specs=len(positives),positive_domain_sets=sorted({r['candidate']['conservative_family'] for r in positives}),classifications=dict(Counter(r['classification'] for r in rows)),reasons=dict(Counter(r.get('reason','measured') for r in rows)),sensitivity_measurements=len(measures),download_failures=errs,model_generations=0)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['prepare','screen']);args=parser.parse_args()
    if args.step=='prepare':prepare()
    else:screen()
