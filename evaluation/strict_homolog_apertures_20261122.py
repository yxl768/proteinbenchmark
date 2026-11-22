"""Follow the three isolated families with complete grid assays into different accessions."""
from collections import Counter,defaultdict
from itertools import combinations
import inspect
import re

from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import strict_public_pairs_20261122 as public
from evaluation.native_family_packet_20261115 import freeze


NAME='strict_homolog_apertures_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
SOURCE_NAMES=['strict_near_complete_20261121','strict_all_reference_states_20261121',
              'strict_associated_chemistry_20261121','strict_model_enzyme_census_20261121','strict_new_reference_siblings_20261121']


def run():
    sources={};prior=set();motifs=defaultdict(set);count=0
    for n in SOURCE_NAMES:
        path=ROOT/'review'/n/'geometry_cases.jsonl';sources[n]=sha256(path)
        for row in read_jsonl(path):
            if not row.get('checks'):continue
            c=row['candidate'];count+=1;prior.add(c['uniprot_id'])
            for d in c['conservative_family'].split('+'):motifs[d.removeprefix('CATH:')].update(c['source_pfams'])
    assert count==11 and len(motifs)==len(prior)==3
    table=public.siblings.recovered.release.RES/'cath-domain-list.txt'
    assert sha256(table)==load(table.with_suffix('.txt.source.json'))['sha256']
    reg=load(ROOT/'experiments/strict_sugar_siblings_20261122/exclusion_registry.json')
    assert not set(reg['CATH'])&set(motifs) and not set(reg['Pfam'])&set.union(*motifs.values())
    idx=public.census.idx;enzymes=public.enzymes;green=enzymes.ahoj.plants
    taxa=set(map(int,load(enzymes.EXP/'source_taxa.json')['taxa']))|idx.parent.motion.TAXA|set(green.crop.CROPS)|set(map(int,load(green.EXP/'source_taxa_and_entries.json')['taxa']))
    freeze(EXP/'homolog_rule.json',dict(code=sha256(__file__),assays=sources,source_positions=count,
        target_domain_to_pfam={k:sorted(v) for k,v in motifs.items()},excluded_source_accessions=sorted(prior),released_CATH=sha256(table),
        taxa=sorted(taxa),selection='Register all three CATH/Pfam combinations for which an earlier family-isolated site passed the aperture step and received the full grid assay. Exclude every original accession. Enumerate all other single-protein entries annotated with the same CATH on the candidate chain in the frozen CATH release and the same Pfam in RCSB, from the registered food, model, environmental, animal and plant source organisms. Both states must be <=2.5 A X-ray, chemically and stoichiometrically identical and have different entries. Enumerate every nonbuffer CCD present in only one state and both directions. Carry forward every prior family and downstream local atom, assembly, gate, volume and sensitivity criterion. No model answers or new-homolog geometric results used for the nominations.'))
    candidate=defaultdict(dict)
    for ln in table.read_text(encoding='ascii').splitlines():
        c=ln.split()
        if len(c)<6:continue
        sf='.'.join(c[1:5])
        if sf in motifs:candidate[c[0][:4].upper()].setdefault(c[0][4],set()).add(sf)
    origin=public.census.entry_metadata(RES/'cath_metadata',set(candidate))
    reasons=Counter();entities=defaultdict(list);eligible=set();solvent=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    def relevant(t):
        tax={v['ncbi_taxonomy_id'] for v in t['rcsb_entity_source_organism'] or []}
        u=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        return bool(tax and tax<=taxa and len(u)==1 and u[0] not in prior)
    for pdb,e in origin.items():
        proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        if pdb in reg['PDB']:reasons['previous_PDB']+=1;continue
        if len(proteins)!=1 or not relevant(proteins[0]):reasons['protein_entity_count_taxon_or_source_accession']+=1;continue
        resolution=e['rcsb_entry_info']['resolution_combined'] or []
        if not resolution or min(resolution)>2.5 or not any(v['method']=='X-RAY DIFFRACTION' for v in e['exptl']):reasons['diffraction']+=1;continue
        t=proteins[0];u=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'][0]
        seq=idx.parent.base.bank.sequence(t);chemical=''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split())
        if not 30<=len(seq)<=800:reasons['length']+=1;continue
        pf={v['rcsb_pfam_accession'] for v in t['pfams'] or []}
        if pf&set(reg['Pfam']):reasons['old_Pfam']+=1;continue
        lig={v['pdbx_entity_nonpoly']['comp_id'] for v in e['nonpolymer_entities'] or []}-solvent
        for ch in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
            valid=[sf for sf in candidate[pdb].get(ch,[]) if pf&motifs[sf]]
            if valid:entities[(u,seq,chemical,tuple(sorted(valid)))].append((pdb,ch,lig));eligible.add(pdb)
        reasons['eligible' if pdb in eligible else 'chain_specific_Pfam_or_CATH']+=1
    pairs={}
    for (u,seq,chemical,sfs),states in entities.items():
        for a,b in combinations(states,2):
            if a[0]==b[0]:continue
            for left,right in ((a,b),(b,a)):
                if any(re.fullmatch('[A-Z0-9]{1,3}',s) for s in right[2]-left[2]):
                    pairs[left[0],left[1],right[0],right[1]]=[u,*sfs]
    freeze(OUT/'homolog_census.json',dict(released_entries=len(candidate),fetched=len(origin),eligible_entries=len(eligible),construct_groups=len(entities),
        new_accessions=sorted({u for u,*_ in entities}),directed_chain_pairs=len(pairs),physical_pairs=len({tuple(sorted([a,b])) for a,ac,b,bc in pairs}),
        entry_reasons=dict(reasons)))
    def make_pairs(study,res):return pairs,{'homolog_rule.json':sha256(EXP/'homolog_rule.json'),'homolog_census.json':sha256(OUT/'homolog_census.json')}
    body=inspect.getsource(public.run)
    left=body.index('    def allowed(t):');right=body.index('    def chem(t):',left)
    body=body[:left]+'    allowed=allowed_homolog\n'+body[right:]
    extra=('strict_cazyme_pairs_20261122','strict_d3pm_archive_20261122','strict_sugar_siblings_20261122','strict_unexposed_complex_sites_20261122','strict_compatible_solutes_20261122')
    assert body.count('old_files=[ROOT')==1
    body=body.replace('old_files=[ROOT','cohort_names=(*cohort_names,*additional_history)\n    old_files=[ROOT')
    body=body.replace('All author-listed pairs irrespective of motion magnitude or model output.','All new accession pairs nominated by the preregistered CATH and Pfam overlap. Independently recheck all historical exposures.')
    ns=dict(public.__dict__,source_pairs=make_pairs,allowed_homolog=relevant,additional_history=extra,
        STUDIES={'homolog':(NAME,'New accessions in all three previously isolated aperture-change domain types','https://www.cathdb.info/')})
    exec(compile(body,'<homolog enumeration followed by the registered pocket assay>','exec'),ns);ns['run']('homolog')
    print('HOMOLOGS',load(OUT/'homolog_census.json'),load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
