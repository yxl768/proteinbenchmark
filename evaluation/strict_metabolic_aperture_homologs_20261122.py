"""Follow complete, aperture-only metabolic and plant carrier sites into other accessions."""
from collections import defaultdict
import inspect
from conformation_grounding.io import ROOT,read_jsonl,sha256
from evaluation import strict_homolog_apertures_20261122 as parent
from evaluation.native_family_packet_20261115 import freeze

NAME='strict_metabolic_aperture_homologs_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ACCESSIONS={'P35844','P0ABH7','P23007','P05187','Q9ZVL6','P10968','A0A075DN54'}
SOURCES=['strict_rcsb_census_20261121','strict_observed_constructs_20261121','strict_near_complete_20261121',
         'strict_crop_constructs_20261121','strict_all_reference_states_20261121','strict_associated_chemistry_20261121',
         'strict_green_metabolism_20261121','strict_ahoj_curated_20261121']


def anchor():
    src={};motifs=defaultdict(set);seen=set();count=0
    for name in SOURCES:
        path=ROOT/'review'/name/'geometry_cases.jsonl';src[name]=sha256(path)
        for r in read_jsonl(path):
            c=r['candidate']
            if c['uniprot_id'] not in ACCESSIONS or r.get('reason')!='aperture_below_frozen_margin':continue
            seen.add(c['uniprot_id']);count+=1
            combo=tuple(sorted(c['conservative_family'].removeprefix('CATH:').split(',')))
            motifs[','.join(combo)].update(c['source_pfams'])
    assert seen==ACCESSIONS and len(motifs)==7
    return src,seen,motifs,count


def run():
    fn=inspect.getsource(parent.run)
    a=fn.index('    sources={}');b=fn.index('    table=',a)
    fn=fn[:a]+'    sources,prior,motifs,count=anchor()\n'+fn[b:]
    old="assert not set(reg['CATH'])&set(motifs)"
    fn=fn.replace(old,"components={d for k in motifs for d in k.split(',')}\n    assert not set(reg['CATH'])&components")
    a=fn.index('    candidate=defaultdict(dict)');b=fn.index('    origin=',a)
    fn=fn[:a]+'''    raw_chains=defaultdict(set)
    for line in table.open(encoding='ascii'):
        c=line.split()
        if len(c)>5 and c[1] in ('1','2','3','4','6'):
            raw_chains[c[0][:4].upper(),c[0][4]].add('.'.join(c[1:5]))
    candidate=defaultdict(dict)
    for (pdb,ch),domains in raw_chains.items():
        key=','.join(sorted(domains))
        if key in motifs:candidate[pdb][ch]={key}
'''+fn[b:]
    old="if pf&motifs[sf]";assert fn.count(old)==1;fn=fn.replace(old,"if (pf&motifs[sf] or (not motifs[sf] and pf))")
    old=",'strict_compatible_solutes_20261122')";assert fn.count(old)==1
    fn=fn.replace(old,", 'strict_compatible_solutes_20261122','strict_homolog_apertures_20261122')")
    a=fn.index("selection='Register all three");b=fn.index("'))",a)
    rule=('Use seven natural metabolic and plant-carrier proteins with verified complete historic sites at which the fixed aperture did not pass the margin. '
          'Their functions are citrate metabolism, phosphatase activity, plant secondary metabolism, plant sugar recognition or sterol transfer. '
          'Exclude all seven original accessions. For other accessions require the same complete released CATH chain architecture, shared source Pfam where present, a classified Pfam in the new target and the same previously isolated family regime. '
          'Use every eligible single-protein entry in the registered species, with exact target constructs across independent PDB files, <=2.5 A diffraction and every single nonbuffer bound-specific CCD. '
          'The previous targets only nominate homologs: new site geometry, thresholds and family holdout are independently assessed.')
    fn=fn[:a]+"selection='"+rule+fn[b:]
    freeze(EXP/'implementation.json',dict(source=sha256(parent.__file__),cohort=sha256(__file__),anchors=sorted(ACCESSIONS),sources=SOURCES))
    env=dict(parent.__dict__,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,__file__=__file__,anchor=anchor)
    exec(compile(fn,'<complete-CATH-architecture metabolic homolog screen>','exec'),env);env['run']()


if __name__=='__main__':run()
