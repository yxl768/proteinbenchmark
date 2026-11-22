"""Screen other natural metabolic proteins belonging to the two isolated MOAD enzyme families."""
from collections import defaultdict
from itertools import permutations
from unittest.mock import patch

from conformation_grounding.io import ROOT,load,sha256
from evaluation import strict_public_pairs_20261122 as screen
from evaluation.md_reaudit_pockets_20261114 import fetch
from evaluation.native_family_packet_20261115 import freeze


NAME='strict_moad_metabolic_homologs_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PARENT='strict_moad_ligand_sites_20261122'
SOURCE='Other metabolic enzymes in the two previously isolated LBSp homologous superfamilies'


def search(study,res):
    parent=ROOT/'experiments'/PARENT/'ecod_qualified_candidates.json'
    motifs=defaultdict(set);previous_accessions=set()
    for r in load(parent):
        previous_accessions.add(r['uniprot_id'])
        for sf in r['conservative_family'].split('+'):
            motifs[sf.removeprefix('CATH:')].update(r['source_pfams'])
    assert len(motifs)==len(previous_accessions)==2
    table=screen.siblings.recovered.release.RES/'cath-domain-list.txt'
    assert sha256(table)==load(table.with_suffix('.txt.source.json'))['sha256']
    freeze(EXP/'homolog_rule.json',dict(code=sha256(__file__),cath_release=sha256(table),parent=sha256(parent),
        domain_and_pfam={k:sorted(v) for k,v in motifs.items()},exclude_original_accessions=sorted(previous_accessions),
        design='All other accessions of the two LBSp metabolic enzyme families passing the project eligibility screen. Use every matching released CATH and deposited Pfam, matched chemical X-ray structure and bound-specific nonbuffer ligand. Enumerate both directions and every chain copy.'))
    domains=defaultdict(set)
    for line in table.read_text(encoding='ascii').splitlines():
        s=line.split()
        if len(s)>5 and (sf:='.'.join(s[1:5])) in motifs:domains[s[0][:4].upper(),s[0][4]].add(sf)
    ids={p for p,ch in domains};entries=screen.census.entry_metadata(RES/'cath_metadata',ids)
    replacements={}
    for pdb in sorted(ids-entries.keys()):
        path=RES/'status'/(pdb+'.json');fetch('https://data.rcsb.org/rest/v1/holdings/status/'+pdb,path)
        h=load(path)['rcsb_repository_holdings_combined'];assert h['status']=='REMOVED'
        replacements[pdb]=h.get('id_code_replaced_by_latest')
    new={v for v in replacements.values() if v and v not in entries}
    if new:
        restored=screen.census.entry_metadata(RES/'replacement_metadata',new)
        assert restored.keys()==new
        for pdb in restored:
            for sf,ds in screen.census.idx.parent.base.family.mappings(pdb).get('CATH',{}).items():
                if sf in motifs:
                    for m in ds['mappings']:domains[pdb,m['chain_id']].add(sf)
        entries.update(restored)
    idx=screen.census.idx
    taxa=set(load(ROOT/'experiments'/PARENT/'selection_protocol.json')['selection']['taxa'])
    registry=load(ROOT/'experiments'/PARENT/'exclusion_registry.json');previous_pdb=set(registry['PDB'])
    assert not set(registry['Pfam'])&set.union(*motifs.values())
    groups=defaultdict(dict);eligible=set()
    solvent=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    for pdb,e in entries.items():
        proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        if pdb in previous_pdb or len(proteins)!=1:continue
        t,=proteins;uid=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        species={r['ncbi_taxonomy_id'] for r in t['rcsb_entity_source_organism'] or []}
        rez=e['rcsb_entry_info']['resolution_combined'] or []
        if not (len(uid)==1 and uid[0] not in previous_accessions and species and species<=taxa and rez and 0<min(rez)<=2.5 and any(m['method']=='X-RAY DIFFRACTION' for m in e['exptl'])):continue
        seq=idx.parent.base.bank.sequence(t);chem=''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split())
        pfams={v['rcsb_pfam_accession'] for v in t['pfams'] or []}
        if not 30<=len(seq)<=800 or pfams&set(registry['Pfam']):continue
        ligands={v['pdbx_entity_nonpoly']['comp_id'] for v in e['nonpolymer_entities'] or []}-solvent
        for chain in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
            for sf in domains[pdb,chain]:
                if pfams&motifs[sf]:
                    groups[uid[0],seq,chem,sf][pdb,chain]=ligands
                    eligible.add(pdb)
    pairs={}
    for (u,seq,chem,sf),states in groups.items():
        for a,b in permutations(states,2):
            if a[0]!=b[0] and states[b]-states[a]:pairs[a[0],a[1],b[0],b[1]]=[u,sf]
    data=dict(released_entries=len(ids),obsolete_replacements=replacements,additional_replacement_entries=sorted(new),
        eligible_entries=len(eligible),other_accessions=sorted({k[0] for k in groups}),directed_chain_pairs=len(pairs),
        distinct_physical_pairs=len({tuple(sorted((a,b))) for a,ac,b,bc in pairs}))
    freeze(OUT/'homolog_census.json',data)
    return pairs,{'rule':sha256(EXP/'homolog_rule.json'),'census':sha256(OUT/'homolog_census.json')}


def run():
    prior=load(ROOT/'experiments/strict_moad_site_siblings_20261122/selection_protocol.json')['selection']['prior_sha256']
    listed=[f.split('/')[1] for f in prior if f.startswith('experiments/') and f.endswith('/source_sample.json')]
    extra=[n for n in listed if n not in {*screen.evidence.COHORTS,*screen.evidence.FORMAL_RECOVERIES,'strict_food_lipases_20261122','strict_gate_carriers_20261122'}]
    extra.append('strict_moad_site_siblings_20261122')
    register=screen.census.register
    def record(exp,origin,settings):
        return register(exp,origin,dict(settings,cohort_implementation=sha256(__file__),
            design='Test every different-accession pair in the separately frozen homolog census. Independently apply the same metabolic source scope, exact construct, whole-entry family isolation, and existing local atom, geometric and sensitivity checks on original coordinates.'))
    with patch.dict(screen.STUDIES,{'relatives':(NAME,SOURCE,'https://www.cathdb.info/')}), \
            patch.object(screen,'source_pairs',search),patch.object(screen.census,'register',record), \
            patch.object(screen.evidence,'FORMAL_RECOVERIES',(*screen.evidence.FORMAL_RECOVERIES,*extra)):
        screen.run('relatives')


if __name__=='__main__':run()
