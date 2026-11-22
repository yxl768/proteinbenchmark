"""Revisit unassigned experimental chains using the released CATH 4.4 domain list and SEQRES boundaries."""
from collections import Counter, defaultdict
import re

from conformation_grounding.io import ROOT, dump, fetch, load, read_jsonl, sha256, write_jsonl
from evaluation import strict_reaudit_evidence_20261121 as evidence
from evaluation import strict_recent_deposits_20261121 as recent
from evaluation.pocket_family_blind_20261115 import freeze

NAME='cath_released_domain_audit_20261121'
EXP,OUT=(ROOT/dir/NAME for dir in ('experiments','review'))
RES=ROOT/'resources/cath_release_audit_20261121'
SOURCE='https://download.cathdb.info/cath/releases/latest-release/cath-classification-data/'


def run():
    filenames=('cath-domain-list.txt','cath-domain-boundaries-seqreschopping.txt')
    paths=[]
    for name in filenames:
        path=RES/name;fetch(SOURCE+name,path)
        rec=load(path.with_suffix('.txt.source.json'));assert rec['sha256']==sha256(path)
        paths.append(path)
    assert 'v4.4.0' in paths[0].open(encoding='ascii').read(500)
    hist=load(ROOT/'review/remaining_units_20261120/latest_verified.json')['strict_pockets']['inputs_sha256']
    cohorts=set(evidence.COHORTS)|{recent.NAME}
    cohorts.update(p.split('/')[1] for p in hist if p.startswith('review/') and p.endswith('/geometry_cases.jsonl'))
    registry=load(recent.EXP/'exclusion_registry.json'); previously=set(registry['PDB']); wanted=set(previously)|{'4YLF','4YRY'}
    by_spec={};files={};coverage_rejections=Counter()
    for n in sorted(cohorts):
        e=ROOT/'experiments'/n;out=ROOT/'review'/n
        inputs=[out/'family_audit.jsonl',out/'domain_completeness_audit.jsonl',e/'source_sample.json',e/'original_entries.json']
        if not all(p.is_file() for p in inputs):continue
        files.update((p.relative_to(ROOT).as_posix(),sha256(p)) for p in inputs)
        rejected={r['candidate_id'] for r in read_jsonl(inputs[0]) if r.get('status')=='CATH_missing_or_discordant' and r.get('candidate_id')}
        for r in read_jsonl(inputs[1]):
            bad={c.get('reason') for c in r.get('checks',[]) if c.get('reason')!='pass'}
            if bad=={'incomplete_or_unclassified_domain_coverage'}:rejected.add(r['candidate_id'])
        source=load(inputs[2]);records=load(inputs[3]);coverage_rejections[n]=len(rejected)
        for r in source:
            if r.get('physical_sampling_sha256') not in rejected:continue
            key=tuple(r[k] for k in ('apo','holo','apo_chain','holo_chain','ligand'))
            if key in by_spec:continue
            checks=[]
            for p,target in ((r['apo'],r['apo_chain']),(r['holo'],r['holo_chain'])):
                proteins=[s for s in records[p]['polymer_entities'] if s['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                for entity in proteins:
                    ident=entity['rcsb_polymer_entity_container_identifiers'];chains=ident['auth_asym_ids']
                    length=len(''.join(entity['entity_poly']['pdbx_seq_one_letter_code_can'].split()))
                    if target in chains:checks.append((p,target,length,'target'))
                    elif length>=80:checks.append((p,chains[0],length,'partner'))
            wanted.update([r['apo'],r['holo']]);by_spec[key]=(n,r,checks)
    protocol=dict(source={p.name:dict(url=SOURCE+p.name,sha256=sha256(p)) for p in paths},version='4.4.0',
        previous_registry=sha256(recent.EXP/'exclusion_registry.json'),inputs_sha256=files,code_sha256=sha256(__file__),
        selection='All retrievable directed specifications in the named previous screens with a missing/discordant target CATH assignment or only a <80% classified coverage failure amongst the checked chains. Use author-chain identifiers and the released CATH SEQRES-space boundaries. Check both target chains and the first author chain of each other folded partner. Retain only matching nonempty target CATH sets and >=80% release coverage on every required chain; exclude any CATH present in either the old registry or the same release for any PDB in that registry. This is a metadata recovery only; every candidate still requires all original sequence, ECOD, Pfam, chemistry and site geometry gates. No CATH-B provisional assignments or homology-based substitution.')
    freeze(EXP/'protocol.json',protocol)
    domains={};ranges={}
    with paths[0].open(encoding='ascii') as fp:
        for line in fp:
            if line.startswith('#') or line[:4].upper() not in wanted:continue
            cols=line.split();domain=cols[0]
            if cols[1] in {'1','2','3','4'}:domains[domain]='.'.join(cols[1:5])
    with paths[1].open(encoding='ascii') as fp:
        for line in fp:
            if line[:4].upper() not in wanted:continue
            domain,parts=line.split()
            if domain not in domains:continue
            segments=[]
            for segment in parts.split(','):
                m=re.fullmatch(r'(\d+)-(\d+)',segment);assert m,(domain,segment)
                lo,hi=map(int,m.groups());assert 1<=lo<=hi;segments.append([lo,hi])
            ranges[domain]=segments
    chain_map=defaultdict(list)
    for d,c in domains.items():
        if d in ranges:chain_map[d[:4].upper(),d[4]].append((d,c,ranges[d]))
    excluded=set(registry['CATH'])|{c for d,c in domains.items() if d[:4].upper() in previously}
    def check(p,chain,length,role):
        members=chain_map.get((p,chain),[]);positions=set();mismatch=False
        for d,_,segments in members:
            for a,b in segments:
                if b>length:mismatch=True
                else:positions.update(range(a,b+1))
        cath=sorted({c for _,c,_ in members})
        return dict(pdb=p,chain=chain,role=role,sequence_length=length,domains=members,CATH=cath,coverage=0.0 if mismatch else len(positions)/length,
                    boundary_exceeds_construct=mismatch,prior_overlap=sorted(set(cath)&excluded))
    all_cases=[];passing=[]
    for key,(n,r,units) in sorted(by_spec.items()):
        result=[check(*u) for u in units];target=[x for x in result if x['role']=='target'];assert len(target)==2
        reasons=[]
        if not all(x['CATH'] for x in target) or target[0]['CATH']!=target[1]['CATH']:reasons.append('target_family_missing_or_discordant')
        if any(x['coverage']<.8 for x in result):reasons.append('release_coverage_below_80pct')
        if any(x['prior_overlap'] for x in result):reasons.append('prior_superfamily')
        all_cases.append(dict(source_cohort=n,unit=key,checks=result,reasons=reasons))
        if not reasons:passing.append(dict(source_cohort=n,original_spec=r,checks=result))
    states=read_jsonl(ROOT/'review/native_flavin_family_20261121/family_audit.jsonl')[0]['checks']
    ns=recent.census.idx.parent.base.bank
    meta=recent.census.entry_metadata(RES/'native_metadata',{'4YLF','4YRY'})
    native=[]
    for x in states:
        entity,=[e for e in meta[x['pdb']]['polymer_entities'] if x['chain'] in e['rcsb_polymer_entity_container_identifiers']['asym_ids']]
        ident=entity['rcsb_polymer_entity_container_identifiers'];i=ident['asym_ids'].index(x['chain'])
        native.append(check(x['pdb'],ident['auth_asym_ids'][i],len(ns.sequence(entity)),'native_partner'))
    write_jsonl(OUT/'released_domain_checks.jsonl',all_cases);write_jsonl(OUT/'pocket_candidates.jsonl',passing)
    dump(OUT/'native_release_checks.json',native)
    report=dict(release='4.4.0',candidate_cohorts=len(coverage_rejections),unique_unresolved_specs=len(all_cases),
        checked_PDBs=len({p for k in by_spec for p in k[:2]}),qualifying_for_recheck=len(passing),
        reasons=dict(Counter(x for r in all_cases for x in r['reasons'])),historical_PDBs=len(previously),excluded_classified_superfamilies=len(excluded),
        native_partner_chains=len(native),native_release_coverage_pass=sum(bool(x['CATH']) and x['coverage']>=.8 for x in native),
        direct_release_sources=protocol['source'])
    dump(OUT/'summary.json',report);print('RELEASED_CATH',report,flush=True)


if __name__=='__main__':run()
