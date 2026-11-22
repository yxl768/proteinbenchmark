"""Follow explicit nutrient-metabolism partner identities across all their common PDB deposits."""
from concurrent.futures import ThreadPoolExecutor
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import native_amino_acid_partners_20261122 as parent
from evaluation import native_digestive_partners_20261122 as census
from evaluation import native_digestive_observed_20261122 as measured


NAME='native_nutrient_accessions_20261122'
OBS='native_nutrient_observed_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
SYSTEMS=(('Q9X0C6','Q9X0C8'),('Q7SIB9','Q7SIC0'),('Q8L940','Q9ZNR6'),('P0A6A8','P0A953'),
         ('P0A6A8','P0AAI5'),('P76014','P76015'),('P96618','P80643'))
NAMES=re.compile(r'imidazole|glutaminase|cyclase|histidine biosynth|pyridox|PDX1|acyl.carrier|acyl.*synthase|dihydroxyacetone',re.I)


def run():
    freeze=census.freeze
    source=parent.OUT/'entry_audit.jsonl'
    ids={r['pdb'] for r in read_jsonl(source)}
    observed=set()
    for f in (parent.RES/'metadata').glob('*.json'):
        if f.name.endswith('.source.json'):continue
        assert sha256(f)==load(f.with_suffix('.source.json'))['sha256']
        data=load(f);entries=data['data']['entries'] if isinstance(data,dict) else data
        for e in entries:
            if e['rcsb_id'] not in ids:continue
            acc=[a for t in e['polymer_entities'] for a in (t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])]
            if len(acc)==2:observed.add(tuple(sorted(acc)))
    assert all(tuple(sorted(s)) in observed for s in SYSTEMS)
    def shared(_name,_tax,_words):
        us=sorted(set().union(*map(set,SYSTEMS)))
        with ThreadPoolExecutor(max_workers=3) as pool:
            raw=dict(zip(us,pool.map(lambda u:sorted(census.base.api.search_accession(RES/'accessions',u)),us)))
        selected={'_'.join(s):sorted(set(raw[s[0]])&set(raw[s[1]])) for s in SYSTEMS}
        freeze(EXP/'shared_deposits.json',selected)
        all_ids={p for ps in selected.values() for p in ps}
        entries=census.base.census.entry_metadata(RES/'all_metadata',all_ids)
        assert set(entries)==all_ids
        qualified={p for p,e in entries.items() if (rr:=e['rcsb_entry_info']['resolution_combined'])
                   and 0<min(rr)<=2.5 and any(v['method']=='X-RAY DIFFRACTION' for v in e['exptl'])}
        freeze(EXP/'method_and_resolution.json',{'retained':sorted(qualified),'excluded':sorted(all_ids-qualified)})
        return qualified
    def register(path,value):
        if path==EXP/'protocol.json':
            value=dict(value,implementation=sha256(EXP/'implementation_preflight.py'),enumeration_code=sha256(census.__file__),partners=[list(s) for s in SYSTEMS],
                nomination_sha256=sha256(source),selection='For seven natural two-protein combinations identified in the registered metadata, enumerate all entries carrying both UniProt accessions independent of descriptions in the RCSB search index. Partners belong to histidine biosynthesis, plant vitamin B6 metabolism, fatty acid metabolism or sugar metabolism. Require exact deposited target and partner constructs, both distinct annotated protein partners, both source taxa consistent, X-ray <=2.5 A, no prior native Pfam or previously measured pair. Check the actual biological assembly in every pair and both complete and commonly observed backbone conditions. For a newly changing pair, verify two independent crystal datasets and both families, and review interpartner covalent crosslinks before native QA.')
            freeze(EXP/'metadata_filter_execution.json',dict(registered_code=value['implementation'],corrected_code=sha256(__file__),
                reason='The accession intersection includes NMR and lower-resolution structures. Apply the already registered X-ray <=2.5 A rule before passing entries to the enumerator, which requires a prefiltered input. No new paired coordinates or labels had been measured.'))
        freeze(path,value)
    with patch.multiple(census,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,TAXA=parent.TAXA,TERMS=(),PROTEINS=NAMES,freeze=register),patch.object(census.base,'search',shared):
        census.run()
    target=ROOT/'experiments'/OBS
    def geom_freeze(path,value):
        if path==target/'protocol.json':
            value=dict(value,implementation=sha256(__file__),geometry_program=sha256(measured.__file__),
                scope='All new exact-construct pairs of the seven registered partner systems, same deposited assembly 1, previous common backbone and 7/9 A rules, second coordinate implementation and independent quality checks.')
        freeze(path,value)
    with patch.object(census,'OUT',OUT),patch.multiple(measured,NAME=OBS,EXP=target,OUT=ROOT/'review'/OBS,freeze=geom_freeze):
        measured.run()


if __name__=='__main__':run()
