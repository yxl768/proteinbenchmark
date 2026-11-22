"""Static scope check only; never count these as parser or LLM executions."""
import ast
from conformation_grounding.io import ROOT,dump,sha256,load

def main():
    base=ROOT/'resources/remaining_tasks_20261113/native_llm_sources/ocx-lab_STELLA'
    source=base/'stella/model/multimodal_encoder/prot_struc_encoder.py'
    precompute=base/'scripts/precompute_embeddings.py'
    evidence=[]
    for p in (source,precompute):
        t=ast.parse(p.read_text());calls=[]
        for n in ast.walk(t):
            if not isinstance(n,ast.Call):continue
            keywords={k.arg:ast.unparse(k.value) for k in n.keywords}
            if keywords.get('truncation')=='True' and keywords.get('max_length')=='1021':
                calls.append(dict(kind='sequence_tokenization_limit',line=n.lineno,call=ast.unparse(n)))
            if keywords.get('chains')=="['A']":
                calls.append(dict(kind='explicit_chain_A',line=n.lineno,call=ast.unparse(n)))
        evidence.append(dict(path=str(p.relative_to(ROOT)),sha256=sha256(p),source=load(p.with_suffix(p.suffix+'.source.json')),calls=calls))
    assert any(c['kind']=='explicit_chain_A' for e in evidence for c in e['calls'])
    assert sum(c['kind']=='sequence_tokenization_limit' for e in evidence for c in e['calls'])==2
    result=dict(evidence=evidence,actual_preprocessing_calls=0,actual_encoder_forwards=0,actual_llm_generations=0,
        findings=['SaProt raw input explicitly selects chain A in this fixed source.',
            'Prot2Text has a graph-encoding branch and an explicit 1021-token sequence limit. Its complete-complex graph and matched trained STELLA LLM checkpoint remain unverified; do not infer rejection of every complex from the ESM3 result.',
            'The official OPI-Struc dataset card provides annotations and says structure embeddings must be generated locally; it is not a drop-in set of answers for this benchmark.'],
        official_dataset_url='https://huggingface.co/datasets/BAAI/OPI-Struc',
        scope='Static audit, not additional empirical multichain parser tests or model scores.',script_sha256=sha256(__file__))
    dump(ROOT/'review/remaining_tasks_20261114/stella_other_paths_audit.json',result)
    print('STATIC_PATHS_AUDITED; NEW_MODEL_GENERATIONS=0')
if __name__=='__main__':main()
