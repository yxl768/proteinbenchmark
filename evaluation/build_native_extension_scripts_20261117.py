"""Derive separately named packets from validated builders; preserve frozen parents."""
from conformation_grounding.io import ROOT,dump,sha256

def write(name,code):
    compile(code,name,'exec');p=ROOT/name
    if p.exists():assert p.read_text(encoding='utf8')==code,name
    else:p.write_text(code,encoding='utf8',newline='\n')

def render_base_packet(code):
    code=code.replace("EXP=ROOT/'experiments/native_family_qa_20261115'","EXP=ROOT/'experiments/native_extension_qa_base_20261117'")
    code=code.replace("OUT=ROOT/'review/native_family_expansion_20261115'","OUT=ROOT/'review/native_pool_extension_20261117'")
    code=code.replace("'selected_cases_pending_family_audit.jsonl');assert len(cases)==2","'eligible_cases.jsonl');assert len(cases)==1")
    start=code.index('    old,=read_jsonl(');end=code.index('    requests=[];',start)
    code=code[:start]+"    family_audit=load(OUT/'family_independence_audit.json');assert family_audit['passed'] and family_audit['new_native_families']==1\n"+code[end:]
    code=code.replace('assert qi==17 and len(requests)==68','assert qi==9 and len(requests)==36')
    code=code.replace("'native_family_20261115|'","'native_extension_base_20261117|'")
    code=code.replace("date='2026-11-15',questions=qi,requests=len(requests),new_native_families=2,pairs=2","date='2026-11-17',questions=qi,requests=len(requests),new_native_families=1,pairs=1")
    code=code.replace('experiments/native_family_expansion_20261115/protocol.json','experiments/native_pool_extension_20261117/protocol.json')
    code=code.replace('Native joint-chain external diagnostics, two added domain families. Homo-interface and heterointerface remain separate; no strict pocket or family-blind generalization claim.','Native joint-chain diagnostic, one additional native-panel family, already present in historical benchmark CATH registry; no family-blind or strict-pocket claim.')
    code=code.replace('First SHA eligible pair in each annotated Pfam group from all480 frozen pairs, verified with CATH and panel-wide sequence homology. All17 resulting frozen questions, no output selection.','Sole eligible pair from1134 frozen unused native candidates; all9 generated questions; CATH coverage100percent and native-panel MMseqs audit passed. No output selection.')
    code=code.replace('native_family_qa_20261115.zip','native_extension_qa_base_20261117.zip').replace("/'native_family_qa_20261115'","/'native_extension_qa_base_20261117'").replace('deliverables/nf.py','deliverables/nebase.py').replace('new_native_families=2,archive_bytes','new_native_families=1,archive_bytes')
    return code


def render_extension_packet(code):
    code=code.replace('native_completion_20261116','native_extension_qa_20261117')
    code=code.replace("PARENTS = ['native_controls_20261115', 'native_family_qa_20261115']","PARENTS = ['native_extension_qa_base_20261117']")
    code=code.replace("conditions = ['paired','identical_A'] if parent == PARENTS[0] else CONDITIONS","conditions = CONDITIONS")
    code=code.replace("    assert qi==26 and len(requests)==154",'''    assert qi==9 and len(requests)==72
    # Add the three complementary conditions from the separately audited new base packet.
    base_dir=ROOT/'experiments/native_extension_qa_base_20261117'
    base_targets={r['request_id']:r for r in read_jsonl(base_dir/'targets_private.jsonl')}
    for r in read_jsonl(base_dir/'requests.jsonl'):
        if r['condition']=='paired':continue
        requests.append(r);targets.append(base_targets[r['request_id']])
        for f in r['pdb_files']:
            p=EXP/f['path'];p.parent.mkdir(parents=True,exist_ok=True);raw=(base_dir/f['path']).read_bytes()
            if p.exists():assert p.read_bytes()==raw
            else:p.write_bytes(raw)
        checks.append(dict(request_id=r['request_id'],geometry_checked=True,source_packet=base_dir.name))
    assert len(requests)==len(targets)==99 and len({r['request_id'] for r in requests})==99''')
    code=code.replace("date='2026-11-16',requests=154,questions=26,conditions=CONDITIONS","date='2026-11-17',requests=99,questions=9,conditions=CONDITIONS+['sequence','renumber','anonymous']")
    code=code.replace("per_scope='17 existing CRABP/Fab questions x8 conditions; 9 existing hemoglobin questions x paired/identical_A only. No new biological families.'","per_scope='9 questions from one newly added native-panel family x11 conditions. Family already present in historical geometric benchmark; not a family-blind test.'")
    code=code.replace("conditions_by_scope={'new_families':CONDITIONS,'hemoglobin':['paired','identical_A']}","conditions_by_scope={'new_native_family':CONDITIONS+['sequence','renumber','anonymous']}")
    code=code.replace('native_completion_cpu_20261116.py','native_extension_cpu_20261117.py').replace('deliverables/nx.py','deliverables/ne.py')
    # The old builder's namespace replacement does not rename the runner by itself.
    code=code.replace('native_extension_qa_20261117_cpu','native_extension_cpu_20261117')
    return code


def main():
    old=ROOT/'evaluation/native_family_packet_20261115.py'
    old2=ROOT/'evaluation/native_completion_packet_20261116.py'
    write('evaluation/native_extension_base_packet_20261117.py',render_base_packet(old.read_text(encoding='utf8')))
    write('evaluation/native_extension_packet_20261117.py',render_extension_packet(old2.read_text(encoding='utf8')))
    old3=ROOT/'cluster/native_completion_cpu_20261116.py';code=old3.read_text(encoding='utf8')
    code=code.replace("['paired','identical_A']+(['se3'] if 'se3' in by else [])","['paired','identical_A','se3','renumber','anonymous']")
    anchor='            checks.append(dict(pair_id=pair,passed=True,'
    code=code.replace(anchor,"""            identifier_errors={}
            for condition in ['renumber','anonymous']:
                represented=model.projection(features[condition],seq['representation'])['fusion_embedding']
                error=float((represented-fused).abs().max());assert error<=.002
                identifier_errors[condition]=error
"""+anchor)
    code=code.replace('all_backbone_rows_present=True,state_features_differ=True','identifier_projected_errors=identifier_errors,all_backbone_rows_present=True,state_features_differ=True')
    code=code.replace('pb_native_complete','pb_native_extension_20261117')
    write('cluster/native_extension_cpu_20261117.py',code)
    dump(ROOT/'review/native_pool_extension_20261117/builder_derivation.json',dict(parent_builder_sha256={p.name:sha256(p) for p in [old,old2,old3]},deriver_sha256=sha256(__file__),scientific_thresholds_changed=False,base_cases=36,final_cases=99))
if __name__=='__main__':main()
