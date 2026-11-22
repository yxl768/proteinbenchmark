"""Compare frozen pocket and multichain panels with the actual 100-pair E6 pool."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest_bytes
from pathlib import Path
import json
import subprocess

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation.rcsb_discovery_queries_20261120 import fetch_json
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'e6_heldout_family_audit_20261121'
EXP, OUT, RES = (ROOT / folder / NAME for folder in ('experiments','review','resources'))
REF = 'e6_development100_20261120'
FIELDS = '''rcsb_id polymer_entities { entity_poly { pdbx_seq_one_letter_code_can rcsb_entity_polymer_type }
pfams { rcsb_pfam_accession } polymer_entity_instances { rcsb_polymer_entity_instance_container_identifiers { auth_asym_id }
rcsb_polymer_instance_annotation { type annotation_lineage { depth id } } } }'''


def seq_id(seq):
    return digest_bytes(seq.encode('ascii')).hexdigest()


def entries(batch):
    url = 'https://data.rcsb.org/graphql'
    query = '{ entries(entry_ids:'+json.dumps(batch)+') {'+FIELDS+'} }'
    path = RES / (seq_id(query)+'.json')
    receipt = path.with_suffix('.source.json')
    if not path.exists():
        doc = fetch_json(url, {'query':query})
        assert {e['rcsb_id'] for e in doc['data']['entries'] if e} == set(batch)
        freeze(path,doc)
        freeze(receipt,dict(query=query,url=url,sha256=sha256(path)))
    assert sha256(path) == load(receipt)['sha256']
    return load(path)['data']['entries']


def run():
    binding_file = ROOT/'datasets/development100_20261119/raw_bindings.jsonl'
    dev_file = ROOT/'experiments'/REF/'development.jsonl'
    pocket_file = ROOT/'experiments/fixed_roi_blind_qa_20261119/family_exposure.json'
    yeast_file = ROOT/'review/native_stable_diffraction_20261120/family_audit.jsonl'
    old_sites = ROOT/'review/remaining_tasks_20261114/strict_pockets/cases.jsonl'
    fab_file = ROOT/'review/md_reaudit_20261114/fab_pocket_audit/summary.json'
    strict_files = [ROOT/'experiments'/n/'ecod_qualified_candidates.json' for n in (
        'strict_verified_family_states_20261120','strict_remaining_ligand_copies_20261121')]
    split = defaultdict(set)
    for q in read_jsonl(dev_file):split[q['pair_id']].add(q['split'])
    assert len(split)==100 and all(len(role)==1 for role in split.values())
    training = defaultdict(set); seq_expected = defaultdict(set); panels = defaultdict(set)
    for b in read_jsonl(binding_file):
        role, = split[b['pair_id']]
        for v in b['raw'].values():
            key = (Path(v['path']).stem.upper(),v['auth_chain'])
            training[role].add(key);seq_expected[key].add(b['sequence_sha256'])
    assert set(training)=={'train','validation'}
    for case in load(pocket_file)['families']:
        name='continuous/'+case['accession']
        for protein in case['proteins']:
            for chain in protein['chains']:
                key=(protein['pdb'],chain);panels[name].add(key);seq_expected[key].add(seq_id(protein['sequence']))
    for record in read_jsonl(yeast_file):
        if not record['accepted']:continue
        for atom in record['checks']:
            key=(atom['pdb'],atom['chain']);panels['native/yeast_four_chain'].add(key);seq_expected[key].add(atom['sequence_sha256'])
    whole_entries = defaultdict(set)
    for filename in strict_files:
        for case in load(filename):
            whole_entries['candidate/'+case['uniprot_id']].update([case['apo'],case['holo']])
    for row in read_jsonl(old_sites):
        s=row['spec'];whole_entries['historical_strict/'+row['pfam_group']].update([s['apo'],s['holo']])
    fab = load(fab_file)
    assert '4YHM' in json.dumps(fab) and '4YHL' in json.dumps(fab)
    whole_entries['historical_strict/Fab'].update(['4YHM','4YHL'])
    ids = sorted({p for v in [*panels.values(),*training.values()] for p,_ in v} | set().union(*whole_entries.values()))
    freeze(EXP/'protocol.json',dict(inputs_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in
        [binding_file,dev_file,pocket_file,yeast_file,old_sites,fab_file,*strict_files]},
        implementation_sha256=sha256(__file__),pdb_ids=ids,source='RCSB GraphQL author chains, canonical deposited sequence, CATH depth four and Pfam, ECOD official H-group v295.2 from the pinned release. Compare every pocket/heteromer partner against the actual query-bearing training and validation chains. Compare both shared-domain and MMseqs2 criteria; explicitly record missing annotations. Historical panels previously exposed to the models remain retrospective.',
        identity_rule='MMseqs2 easy-search, sensitivity 7.5, e-value <=0.001, 30% identity with both coverages >=0.8, or 40% identity over >=80 residues. Also check exact canonical sequence and PDB accessions shared between panels.'))
    with ThreadPoolExecutor(max_workers=3) as pool:
        current = [e for group in pool.map(entries,[ids[i:i+12] for i in range(0,len(ids),12)]) for e in group]
    assert {e['rcsb_id'] for e in current}==set(ids)
    ecod=official_chain_mapper(set(ids)); chains={}; sequences={}
    for e in current:
        pdb=e['rcsb_id']
        for entity in e['polymer_entities']:
            if entity['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
            seq=''.join(entity['entity_poly']['pdbx_seq_one_letter_code_can'].split()); sid=seq_id(seq)
            pfam={p['rcsb_pfam_accession'] for p in entity['pfams'] or []}
            for inst in entity['polymer_entity_instances']:
                ch=inst['rcsb_polymer_entity_instance_container_identifiers']['auth_asym_id'];key=(pdb,ch)
                cath={item['id'] for a in inst['rcsb_polymer_instance_annotation'] or [] if a['type']=='CATH'
                      for item in a['annotation_lineage'] or [] if item['depth']==4}
                assert not seq_expected.get(key) or seq_expected[key]=={sid},key
                chains[key]=dict(sequence=sid,CATH=cath,Pfam=pfam,ECOD_H={t[-1] for t in ecod.get(key,{}).get('domain_keys',[])})
                sequences[sid]=seq
                for name,pdbs in whole_entries.items():
                    if pdb in pdbs:panels[name].add(key)
    assert set(seq_expected)<=set(chains)
    assert len([n for n in panels if n.startswith('continuous/')])==6
    assert len([n for n in panels if n.startswith('candidate/')])==4
    assert len([n for n in panels if n.startswith('historical_strict/')])==3
    OUT.mkdir(parents=True,exist_ok=True)
    def emit_fasta(name, sets):
        ids=sorted({chains[k]['sequence'] for subset in sets for k in subset})
        path=OUT/(name+'.fasta');body=''.join(f'>{sid}\n{sequences[sid]}\n' for sid in ids)
        if path.exists():assert path.read_text(encoding='ascii')==body
        else:path.write_text(body,encoding='ascii')
        return path
    queries=emit_fasta('query_partners',panels.values());targets=emit_fasta('e6_targets',training.values())
    align=OUT/'mmseqs.tsv';results=defaultdict(set)
    if not align.exists():
        temp=OUT/'mmseqs.partial.tsv'
        args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(queries),str(targets),str(temp),str(OUT/'work'),
              '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4',
              '--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
        temp.replace(align)
    for line in align.read_text().splitlines():
        a,b,pid,length,qcov,tcov,*_=line.split('\t')
        if (float(pid)>=30 and min(float(qcov),float(tcov))>=.8) or (float(pid)>=40 and int(length)>=80):results[a].add(b)
    def summary(keys):
        recs=[chains[k] for k in keys]
        return dict(PDB={p for p,_ in keys},sequence={r['sequence'] for r in recs},
                    **{field:set().union(*(r[field] for r in recs)) for field in ('CATH','Pfam','ECOD_H')})
    def coverage(keys):
        return {f:sum(bool(chains[k][f]) for k in keys) for f in ('CATH','Pfam','ECOD_H')}
    out=[]
    for name,keys in sorted(panels.items()):
        vals=summary(keys)
        for role,seen in sorted(training.items()):
            other=summary(seen);hits={f:sorted(v&other[f]) for f,v in vals.items()}
            hits['MMseqs2']=sorted([a,b] for a in vals['sequence'] for b in results[a]&other['sequence'])
            out.append(dict(panel=name,split=role,overlap=any(hits.values()),hits=hits,query_chains=len(keys),query_annotated=coverage(keys)))
    write_jsonl(OUT/'by_panel_and_split.jsonl',out)
    result=dict(complete=True,development_pairs=len(split),train_pairs=sum(v=={'train'} for v in split.values()),validation_pairs=sum(v=={'validation'} for v in split.values()),
        development_query_chains={k:len(v) for k,v in training.items()},development_annotated={k:coverage(v) for k,v in training.items()},
        overlap_by_panel={n:[r['split'] for r in out if r['panel']==n and r['overlap']] for n in sorted(panels)},
        known_benchmark_question_outputs_added=0,raw_records=len(current),per_panel_sha256=sha256(OUT/'by_panel_and_split.jsonl'),
        input_fasta_sha256=[sha256(queries),sha256(targets)],mmseqs_sha256=sha256(align),
        missing_annotations='A missing domain assignment is uninformative. Report non-overlap only for the named evidence and coverage. Comparison against the E6 pool does not restore blindness to previously seen questions.')
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
