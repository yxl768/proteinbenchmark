"""Independent family and diffraction provenance for the metabolic interface census."""
from collections import Counter, defaultdict
from html import unescape
import re
import subprocess

import gemmi
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation import native_heterocomplexes_20261110 as geometry


NAME='native_glycine_assembly_20261122'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))


def run():
    source=ROOT/'review/native_metabolic_evidence_20261122/pair_evidence.jsonl'
    historical=ROOT/'review/native_rearranged_evidence_20261121/pair_evidence.jsonl'
    records=read_jsonl(source)
    chosen=next(r for r in records if (r['A'],r['B'])==('1WYT','1WYU'))
    idh,=[r for r in read_jsonl(historical) if r['family_clear'] and r['diffraction']['decision']=='distinct']
    raw={r['pdb']:r for r in read_jsonl(ROOT/'review/native_metabolic_common_20261122/observed_atoms.jsonl')}
    article=ROOT/'resources/native_crystal_forms_20261122/article_0.html'
    body=unescape(re.sub('<[^>]+>','',article.read_text(encoding='utf8')))
    assert 'forms I and II were revealed to be Papo and Pholo, respectively' in body
    assert all(s in body for s in ('1WYT','1WYU','1WYV','10.1038/sj.emboj.7600632'))
    states={};crystals={}
    for pdb in ('1WYT','1WYU','1WYV'):
        p=ROOT/raw[pdb]['path'];assert sha256(p)==raw[pdb]['sha256']
        st=geometry.state(p);states[pdb]=st
        b=gemmi.cif.read(str(p)).sole_block()
        def rows(prefix,fields):
            return [[gemmi.cif.as_string(v) for v in row] for row in b.find(prefix,fields)]
        poly={c['label_chain']:c['sequence_sha256'] for c in st['chains']}
        chem={e:tuple(x[2] for x in rows('_entity_poly_seq.',['entity_id','num','mon_id']) if x[0]==e) for e,_ in rows('_entity_poly.',['entity_id','type'])}
        asym=dict(rows('_struct_asym.',['id','entity_id']))
        assert len(chem)==2 and all(asym[c] in chem for c in poly)
        edges=defaultdict(set)
        for kind,a,z in rows('_struct_conn.',['conn_type_id','ptnr1_label_asym_id','ptnr2_label_asym_id']):
            if kind in ('covale','disulf') and a!=z:
                edges[a].add(z);edges[z].add(a)
        for ch in poly:
            frontier=[ch];visited={ch}
            while frontier:
                v=frontier.pop()
                for w in edges[v]-visited:visited.add(w);frontier.append(w)
            assert len(visited&set(poly))==1,(pdb,visited)
        cell=gemmi.read_structure(str(p)).cell
        crystals[pdb]=dict(file=raw[pdb]['path'],sha256=sha256(p),space_group=gemmi.cif.as_string(b.find_value('_symmetry.space_group_name_H-M')),
            cell=list(cell.parameters),detector=rows('_diffrn_detector.',['pdbx_collection_date','detector'])[0],
            growth=rows('_exptl_crystal_grow.',['pdbx_details'])[0][0],
            citations=rows('_citation.',['id','pdbx_database_id_DOI','pdbx_database_id_PubMed']),
            assembly_1=True,partner_copy_counts=dict(Counter(poly.values())),partner_bridging_covalent_links=0,
            chemical_sequences={poly[c]:list(chem[asym[c]]) for c in poly})
    assert crystals['1WYT']['chemical_sequences']==crystals['1WYU']['chemical_sequences']==crystals['1WYV']['chemical_sequences']
    assert crystals['1WYT']['partner_copy_counts']==crystals['1WYU']['partner_copy_counts'] and list(crystals['1WYT']['partner_copy_counts'].values())==[2,2]
    assert len({c['detector'][0] for c in crystals.values()})==3
    assert crystals['1WYT']['space_group']!=crystals['1WYU']['space_group'] and crystals['1WYT']['growth']!=crystals['1WYU']['growth']
    def domains(r,key):
        return {d for side in r['checks'].values() for c in side.values() for d in c[key]}
    assert chosen['family_clear'] and all(c['coverage']>=.8 for sub in chosen['checks'].values() for c in sub.values())
    others=[idh,*[r for r in records if r['system']!=chosen['system']]]
    for other in others:
        for field in ('CATH','Pfam'):assert not domains(chosen,field)&domains(other,field)
    prior=ROOT/'review/native_flavin_family_20261121/previous.fasta'
    ref=prior.read_text().rstrip()+'\n'
    observed=ROOT/'review/native_partial_geometry_20261121/observed_contact_questions.jsonl'
    qs=read_jsonl(observed)+read_jsonl(ROOT/'review/native_metabolic_common_20261122/observed_contact_questions.jsonl')
    for group in sorted({r['system'] for r in others}):
        q=next(q for q in qs if q['group']==group)
        for role,seq in sorted(q['sequences'].items()):ref+='>'+group+'_'+role+'\n'+seq+'\n'
    OUT.mkdir(parents=True,exist_ok=True)
    fasta=OUT/'references.fasta';query=OUT/'queries.fasta'
    for p,txt in [(fasta,ref),(query,''.join('>'+c['sequence_sha256']+'\n'+c['sequence']+'\n' for c in states['1WYT']['chains'][::2]))]:
        if p.exists():assert p.read_text()==txt
        else:p.write_text(txt)
    tsv=OUT/'family_alignment.tsv'
    if not tsv.exists():
        args=[str(ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),'easy-search',str(query),str(fasta),str(tsv),str(OUT/'mmseqs_work'),
            '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4','--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
        with (OUT/'mmseqs.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    for l in tsv.read_text().splitlines():
        q,t,pct,n,qc,tc,*_=l.split('\t')
        assert not ((float(pct)>=30 and min(float(qc),float(tc))>=.8) or (float(pct)>=40 and int(n)>=80))
    assert chosen['diffraction']['decision']=='unresolved'
    result=dict(source=sha256(source),historical=sha256(historical),paper_sha256=sha256(article),
        publication='https://link.springer.com/article/10.1038/sj.emboj.7600632',forms={'1WYT':'I (apo)','1WYU':'II (holo)','1WYV':'II (inhibitor-soaked)'},
        primary=['1WYT','1WYU'],related=['1WYT','1WYV'],system=chosen['system'],structures=crystals,
        chemical_constructs_and_stoichiometry_equal=True,chemical_qualification='Protein constructs and partner stoichiometry match. The cofactor covalently attaches to one subunit in holo; no covalent bridge joins partner chains.',
        independent_datasets_from_crystal_forms=True,earlier_shared_hkl_verdict=chosen['diffraction'],
        family_clear=True,domain_coverage=chosen['checks'],disjoint_from=[r['system'] for r in others],earlier_family_audit=chosen['family_reasons'],
        compared_sequences=ref.count('>'),query_sequences=2,reference_sha256=sha256(fasta),query_sha256=sha256(query),alignment_sha256=sha256(tsv),
        inference='Additional provenance-confirmed system measured in different crystal forms. Ligand and lattice change together. Select apo versus cofactor-only as primary before model outputs; the inhibitor comparison shares the same apo and family.')
    freeze(OUT/'provenance.json',result)
    print('GLYCINE_CRYSTALS',[(k,v['space_group'],v['detector']) for k,v in crystals.items()],result['compared_sequences'])


if __name__=='__main__':run()
