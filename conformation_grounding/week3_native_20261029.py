"""Development-only native integration and observed encoder-input audit.
No heldout request or target is deployed. New version; old packets remain immutable.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import time
from types import SimpleNamespace
from zipfile import ZipFile,ZIP_DEFLATED
from .io import ROOT,load,dump,read_jsonl,write_jsonl,sha256,stamp
from .extension_runner_20261027 import verify as packet_verify,cache_key,export,digest
from .prompts import parse_payload
from .device_audit_20261029 import device_metadata

NAME='prot2chat_week3_development_20261029'
CONDITIONS=['native_structure','native_replaced','native_se3','native_anonymized','sequence_only']

def transform(text,mode):
    output=[]
    for line in text.splitlines():
        if line.startswith('ATOM'):
            if mode=='se3':
                x,y,z=(float(line[a:b]) for a,b in ((30,38),(38,46),(46,54)))
                line=line[:30]+f'{z+31:8.3f}{-x-17:8.3f}{-y+8:8.3f}'+line[54:]
            elif mode=='anonymized':line=line[:21]+'X'+line[22:]
        output.append(line)
    return '\n'.join(output)+'\n'

def validate_pdb(text,sequence,chain='A'):
    from Bio.PDB import PDBParser
    from Bio.Data.PDBData import protein_letters_3to1
    import io
    model=PDBParser(QUIET=True).get_structure('anonymous',io.StringIO(text))
    if len(model)!=1 or len(model[0])!=1 or len(sequence)>512:raise ValueError('Unsupported native structure')
    residues=list(model[0][chain]);coords={}
    if len(residues)!=len(sequence):raise ValueError('Incomplete sequence')
    for i,r in enumerate(residues,1):
        if r.id!=(' ',i,' ') or protein_letters_3to1.get(r.resname)!=sequence[i-1]:raise ValueError('Residue mismatch')
        if len(list(r))!=4 or set(a.id for a in r)!=set(('N','CA','C','O')):raise ValueError('Backbone incomplete')
        for a in r:
            if a.is_disordered() or a.occupancy!=1 or not all(math.isfinite(float(v)) for v in a.coord):raise ValueError('Ambiguous atom')
            coords[f'{i}:{a.id}']=tuple(map(float,a.coord))
    return coords

def expected_encoder_tensors(coords,sequence):
    """Independent single-chain tensor contract derived from pinned tied_featurize."""
    length=len(sequence)
    def pack(values,shape,kind):
        values=list(values)
        return {'shape':shape,'dtype':'torch.float32' if kind=='f' else 'torch.int64',
            'sha256':hashlib.sha256(struct.pack('<'+kind*len(values),*values)).hexdigest()}
    common={'sequence':pack(('ACDEFGHIKLMNPQRSTVWYX'.index(c) for c in sequence),[1,length],'q'),
        'mask':pack([1]*length,[1,length],'f'),'chain_mask':pack([1]*length,[1,length],'f'),
        'residue_idx':pack(range(length),[1,length],'q'),'chain_encoding':pack([1]*length,[1,length],'q')}
    allcoords=[v for i in range(1,length+1) for name in ('N','CA','C','O') for v in coords[f'{i}:{name}']]
    cacoords=[v for i in range(1,length+1) for v in coords[f'{i}:CA']]
    return {'common':common,'backbone_coordinates':pack(allcoords,[1,length,4,3],'f'),
        'ca_coordinates':pack(cacoords,[1,length,3],'f')}


def build(candidates_path=None,out=None):
    out=Path(out or ROOT/'deliverables/week3_native_20261029')
    if out.exists():raise ValueError('Immutable packet exists')
    old=ROOT/'experiments/prot2chat_native_v1';lock=load(old/'request_set.lock.json')
    if sha256(old/'requests.jsonl')!=lock['sha256']:raise ValueError('Frozen legacy requests changed')
    selected=[r for r in read_jsonl(old/'requests.jsonl') if r['question_id'] in ('pair_0030_q01','pair_0030_q02')]
    base={(r['question_id'],r['state']):r for r in selected if r['variant']=='native_structure'}
    seq={(r['question_id'],r['state']):r for r in selected if r['variant']=='sequence_only'}
    inputs={}; rows=[];quantization_max=0.
    def stage(text,sequence,chain='A'):
        coords=validate_pdb(text,sequence,chain)
        digest=hashlib.sha256(text.encode('ascii')).hexdigest();rel='model_inputs/prot2chat/'+digest+'.pdb'
        inputs[rel]=text
        return {'pdb_path':rel,'pdb_sha256':digest,'sequence_length':len(sequence),'native_chain':chain,'query_chain_alias':'chain_q' if chain=='X' else 'chain_1','expected_tensors':expected_encoder_tensors(coords,sequence)}
    for (qid,state),row in sorted(base.items()):
        payload=parse_payload(row['prompt']);sequence=payload['sequence']
        for condition in CONDITIONS:
            source=base[(qid,('B' if state=='A' else 'A'))] if condition=='native_replaced' else row
            prompt=seq[(qid,state)]['prompt'] if condition=='sequence_only' else row['prompt']
            transport=None
            if condition!='sequence_only':
                path=ROOT/source['transport']['pdb_path']
                if sha256(path)!=source['transport']['pdb_sha256']:raise ValueError('Frozen PDB changed')
                text=path.read_text(encoding='ascii')
                original=validate_pdb(text,sequence)
                if condition=='native_se3':text=transform(text,'se3')
                if condition=='native_anonymized':
                    text=transform(text,'anonymized');prompt=prompt.replace('PDB chain A','PDB chain X').replace('chain_1','chain_q')
                transport=stage(text,sequence,'X' if condition=='native_anonymized' else 'A')
                changed=validate_pdb(text,sequence,transport['native_chain'])
                atoms=[a.split(':',1)[1] for a in payload['query_atoms']]
                delta=abs(math.dist(original[atoms[0]],original[atoms[1]])-math.dist(changed[atoms[0]],changed[atoms[1]]))
                quantization_max=max(quantization_max,delta)
                if delta>.002:raise ValueError('Transform geometry changed')
            rid=hashlib.sha256(('week3_native_20261029/'+row['request_id']+'/'+condition).encode()).hexdigest()[:32]
            rows.append({**row,'request_id':rid,'origin_request_id':row['request_id'],'condition':condition,'variant':condition,'pool':'legacy_development','prompt':prompt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'transport':transport})
    # These are encoder/interface audits, not new scored pairs. Never count transformed copies as real structures.
    candidates_path=Path(candidates_path or ROOT/'review/week3_full_20261029/native_audit_candidates.json')
    candidates=load(candidates_path)
    if isinstance(candidates,dict):candidates=candidates['structures']
    from .extension_native_20261027 import backbone,pdb_text
    real=[];seen=set()
    for candidate in sorted(candidates,key=lambda x:(x['pair_id'],x['state'])):
        candidate={**candidate,'split':candidate['recommended_partition'],'heldout_overlap':not candidate['isolation']['passed']}
        if candidate.get('split') not in ('development','quarantine_exposed_component') or candidate.get('heldout_overlap',False) or any(candidate['isolation']['overlaps'].values()):
            raise ValueError('Encoder audit refuses heldout inputs')
        path=ROOT/candidate['raw_path']
        if sha256(path)!=candidate['raw_sha256']:raise ValueError('Audit source changed')
        atoms,eligibility=backbone(path,candidate['label_chain'],candidate['sequence'])
        if not eligibility['eligible']:raise ValueError('Audit eligibility changed')
        text=pdb_text(atoms)
        if hashlib.sha256(text.encode('ascii')).hexdigest()!=candidate['canonical_export_sha256']:raise ValueError('Independent canonical export differs')
        if candidate.get('existing_transport'):
            oldtr=candidate['existing_transport'];oldpath=ROOT/oldtr['pdb_path']
            if sha256(oldpath)!=oldtr['pdb_sha256']:raise ValueError('Existing native input changed')
            oldtext=oldpath.read_text(encoding='ascii')
            oldcoords=validate_pdb(oldtext,candidate['sequence']);newcoords=validate_pdb(text,candidate['sequence'])
            if max(math.dist(oldcoords[k],newcoords[k]) for k in oldcoords)>.002:raise ValueError('Existing input does not match raw source')
            text=oldtext
        tr=stage(text,candidate['sequence'])
        if tr['pdb_sha256'] in seen:continue
        variants={'original':tr}
        if candidate['pair_id'].endswith(':pair_0030'):
            variants['se3']=stage(transform(text,'se3'),candidate['sequence'])
            variants['anonymized']=stage(transform(text,'anonymized'),candidate['sequence'],'X')
        seen.add(tr['pdb_sha256']);real.append({k:v for k,v in candidate.items() if k not in ('source','sequence') }|{'transport':tr,'variants':variants,'audit_only':True})
        if len(real)==10:break
    if len(real)!=10:raise ValueError('Exactly ten distinct strict real audit structures required')
    out.mkdir(parents=True)
    for rel,text in inputs.items():
        p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='ascii',newline='\n')
    write_jsonl(out/'requests.jsonl',rows)
    dump(out/'encoder_audit_inputs.json',{'structures':real,'required_distinct_real_structures':10,'available_distinct_real_structures':len(real),'coverage_requirement_satisfied':True,'source_selection_sha256':sha256(candidates_path),'transforms_are_not_additional_real_structures':True,'performance_pairs_added':0})
    shutil.copyfile(ROOT/'deliverables/prot2chat_assets_20261027.manifest.json',out/'native_assets_expected.json')
    (out/'conformation_grounding').mkdir()
    for name in ('__init__.py','week3_native_20261029.py','week3_native_backend_20261029.py','extension_runner_20261027.py','device_audit_20261029.py','week3.py','run.py','io.py','baselines.py','prompts.py','tool_backend.py','stage_prot2chat_local.py'):
        shutil.copyfile(ROOT/'conformation_grounding'/name,out/'conformation_grounding'/name)
    shutil.copyfile(ROOT/'cluster/extension_budget_check_20261027.py',out/'extension_budget_check_20261027.py')
    shutil.copyfile(ROOT/'cluster/week3_native_20261029.sbatch',out/'week3_native_20261029.sbatch')
    spec={'schema':'week3_native_development_v1','source_plan_sha256':sha256(ROOT/'experiments/paper_core_v2_20261026/experiment.lock.json'),'created_at_utc':stamp(),'source_legacy_request_sha256':lock['sha256'],'source_legacy_target_sha256':lock['targets_sha256'],'max_input_tokens':4096,'max_new_tokens':512,'runs':{NAME:{'pool':'legacy_development','cohort':'two_predeclared_questions_controls','conditions':CONDITIONS,'request_ids':[r['request_id'] for r in rows]}},'evaluator_labels_in_packet':False,'scope':'Development interface audit only. One scored pair, two questions; independent encoder audit structures are not scored pairs. No heldout use.','files':{p.relative_to(out).as_posix():sha256(p) for p in out.rglob('*') if p.is_file()}}
    dump(out/'packet.lock.json',spec);verify(out)
    archive=out.with_suffix('.zip')
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    report={'archive_sha256':sha256(archive),'bytes':archive.stat().st_size,'packet_lock_sha256':sha256(out/'packet.lock.json'),'requests':len(rows),'scored_development_pairs':1,'real_encoder_audit_structures':len(real),'geometry_max_abs_delta':quantization_max,'GPU_executed':False,'ten_structure_input_inventory_satisfied':True,'ten_structure_runtime_audit_status':'not_run'}
    dump(archive.with_suffix('.manifest.json'),report);print(json.dumps(report))

def verify(root):
    root=Path(root).resolve();spec,mapping=packet_verify(root)
    if spec['schema']!='week3_native_development_v1' or set(spec['runs'])!={NAME}:
        raise ValueError('Not the native development packet')
    if len(mapping)!=20 or {r['pair_id'] for r in mapping.values()}!={'pair_0030'}:
        raise ValueError('Native development QA cohort changed')
    if any(r['pool']!='legacy_development' for r in mapping.values()):raise ValueError('Heldout route forbidden')
    plan=load(root/'encoder_audit_inputs.json');items=plan['structures']
    if len(items)!=10 or len({x['transport']['pdb_sha256'] for x in items})!=10:
        raise ValueError('Ten distinct real structures required')
    for item in items:
        if item['split'] not in ('development','quarantine_exposed_component') or item.get('heldout_overlap',False):raise ValueError('Heldout audit source')
        for transport in item['variants'].values():
            path=(root/transport['pdb_path']).resolve()
            if not path.is_relative_to(root/'model_inputs/prot2chat') or sha256(path)!=transport['pdb_sha256']:
                raise ValueError('Transport changed')
    return spec,mapping


def configuration(root,spec):
    run=spec['runs'][NAME]
    return {'schema':'week3_native_development_run_v1','backend':'prot2chat','pool':run['pool'],
        'conditions':run['conditions'],'selected_request_ids':run['request_ids'],
        'packet_lock_sha256':sha256(root/'packet.lock.json'),
        'assets_manifest_sha256':sha256(root/'native_assets_expected.json'),
        'max_input_tokens':4096,'max_new_tokens':512,'do_sample':False,'dtype':'float32','feature_seed':20261008}


def preflight(root,assets,tokenizer_factory=None):
    """CPU only: hash all author assets and tokenize without loading model weights."""
    root=Path(root).resolve();assets=Path(assets).resolve();spec,mapping=verify(root)
    from .stage_prot2chat_local import file_hash
    inventory={}
    for rel,entry in load(root/'native_assets_expected.json')['files'].items():
        path=(assets/rel).resolve()
        if not path.is_relative_to(assets) or path.stat().st_size!=entry['bytes'] or file_hash(path)!=entry['sha256']:
            raise ValueError('Native assets changed: '+rel)
        inventory[rel]={'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}
    if tokenizer_factory is None:
        from transformers import AutoTokenizer
        tokenizer_factory=lambda path:AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    tokenizer=tokenizer_factory(assets/'checkpoint/zcw51699/prot2chat/base_model')
    lengths=[]
    for r in mapping.values():
        ids=tokenizer(f"Human: {r['prompt']}\nAssistant: ",return_tensors=None)['input_ids']
        tensor={'shape':[1,len(ids)],'dtype':'torch.int64','sha256':hashlib.sha256(struct.pack('<'+'q'*len(ids),*ids)).hexdigest()}
        lengths.append({'request_id':r['request_id'],'tokens':len(ids)+(256 if r.get('transport') else 0),'text_tokens':len(ids),'text_input_ids':tensor})
    maximum=max(x['tokens'] for x in lengths)
    if maximum>4096:raise ValueError('Context overflow; no truncation')
    report={'schema':'native_cpu_preflight_v1','packet_lock_sha256':sha256(root/'packet.lock.json'),
        'assets_manifest_sha256':sha256(root/'native_assets_expected.json'),'assets_path':str(assets),
        'asset_stat_inventory':inventory,'tokens':lengths,'max_observed':maximum,
        'no_truncation':True,'assets_verified':True,'model_weights_loaded':False}
    dump(root/'runs'/NAME/'preflight.json',report)
    return report


def check_preflight(root,assets):
    report=load(root/'runs'/NAME/'preflight.json')
    if (report['packet_lock_sha256']!=sha256(root/'packet.lock.json')
        or report['assets_manifest_sha256']!=sha256(root/'native_assets_expected.json')
        or report['assets_path']!=str(assets) or not report['assets_verified']
        or not report['no_truncation'] or report['max_observed']>4096):raise ValueError('CPU preflight identity differs')
    expected=load(root/'native_assets_expected.json')['files']
    if set(expected)!=set(report['asset_stat_inventory']):raise ValueError('Asset inventory differs')
    for rel,record in report['asset_stat_inventory'].items():
        path=(assets/rel).resolve()
        if not path.is_relative_to(assets) or {'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}!=record:
            raise ValueError('Assets changed since CPU hashing; rerun preflight')
    return report


TENSOR_NAMES={'coordinates','sequence','mask','chain_mask','residue_idx','chain_encoding','random_order'}

def tensor_valid(value):
    if not isinstance(value,dict) or not isinstance(value.get('shape'),list) or not value.get('dtype'):
        raise ValueError('Missing actual tensor metadata')
    code=value.get('sha256','')
    if len(code)!=64 or any(c not in '0123456789abcdef' for c in code):raise ValueError('Bad tensor SHA256')


def check_observed(observed,transport):
    if observed['pdb_sha256']!=transport['pdb_sha256'] or observed['encoder_feature_shape']!=[1,transport['sequence_length'],1152]:
        raise ValueError('Observed encoder identity/shape differs')
    tensor_valid({'shape':observed['encoder_feature_shape'],'dtype':'float32','sha256':observed['encoder_feature_sha256']})
    encoders=observed['actual_encoder_inputs']
    if len(encoders)!=9 or {x['encoder'] for x in encoders}!=set(range(1,10)):
        raise ValueError('Nine actual encoder hooks required')
    for encoder in encoders:
        values=encoder['tensors']
        if set(values)!=TENSOR_NAMES:raise ValueError('Actual encoder input signature differs')
        for record in values.values():tensor_valid(record)
        length=transport['sequence_length']
        if values['sequence']['shape']!=[1,length] or values['mask']['shape']!=[1,length]:raise ValueError('Encoder sequence/mask shape differs')
        expected=[1,length,4,3] if encoder['encoder']<=6 else [1,length,3]
        if values['coordinates']['shape']!=expected:raise ValueError('Encoder coordinate shape differs')
        independent=transport['expected_tensors']
        expected_values={**independent['common'],'coordinates':independent['backbone_coordinates' if encoder['encoder']<=6 else 'ca_coordinates']}
        if any(values[name]!=value for name,value in expected_values.items()):raise ValueError('Actual encoder tensors differ from independent coordinate/sequence/mask contract')


def check_audit(root,audit,require_complete=False):
    plan=load(root/'encoder_audit_inputs.json');expected={x['transport']['pdb_sha256']:x for x in plan['structures']}
    if audit.get('inputs_sha256')!=sha256(root/'encoder_audit_inputs.json'):raise ValueError('Audit input identity changed')
    seen=set()
    for record in audit['structures']:
        key=record['input']['transport']['pdb_sha256']
        if key in seen or key not in expected or record['input']!=expected[key]:raise ValueError('Audit structure identity changed')
        seen.add(key);observations=record['observations'];variants=expected[key]['variants']
        if set(observations)!=(set(variants)|{'repeat'}):raise ValueError('Audit controls missing')
        for condition,obs in observations.items():check_observed(obs,variants['original' if condition=='repeat' else condition])
        original=observations['original'];repeat=observations['repeat']
        if not repeat['cache_hit'] or original['encoder_feature_sha256']!=repeat['encoder_feature_sha256'] or original['actual_encoder_inputs']!=repeat['actual_encoder_inputs']:
            raise ValueError('Native cache reused wrong features')
        if 'anonymized' in observations:
            anon=observations['anonymized']
            if original['actual_encoder_inputs']!=anon['actual_encoder_inputs'] or original['encoder_feature_sha256']!=anon['encoder_feature_sha256']:
                raise ValueError('Chain anonymization changed parsed encoder tensors')
        if 'se3' in observations:
            transformed=observations['se3']
            for before,after in zip(original['actual_encoder_inputs'],transformed['actual_encoder_inputs']):
                if before['tensors']['coordinates']['sha256']==after['tensors']['coordinates']['sha256']:
                    raise ValueError('SE3 failed to reach actual encoder input')
                for name in TENSOR_NAMES-{'coordinates'}:
                    if before['tensors'][name]!=after['tensors'][name]:raise ValueError('SE3 altered non-coordinate encoder inputs')
    complete=len(seen)==10 and seen==set(expected)
    paired=[r for r in audit['structures'] if 'se3' in r['observations']]
    if len(paired)==2:
        a,b=(r['observations']['original'] for r in paired)
        if any(x['tensors']['coordinates']['sha256']==y['tensors']['coordinates']['sha256'] for x,y in zip(a['actual_encoder_inputs'],b['actual_encoder_inputs'])):
            raise ValueError('Conformation replacement did not reach actual encoder coordinates')
    if audit.get('completed') and not complete:raise ValueError('Audit falsely claims completion')
    if require_complete and (not complete or not audit.get('completed')):raise ValueError('Native ten-structure audit incomplete')
    return complete


def check_responses(mapping,config,records,preflight_report):
    tokens={r['request_id']:r for r in preflight_report['tokens']}
    if len(tokens)!=len(mapping) or set(tokens)!=set(mapping):raise ValueError('Preflight token inventory differs')
    done={r['request_id']:r for r in records}
    if len(done)!=len(records) or set(done)-set(mapping):raise ValueError('Duplicate or unknown responses')
    for rid,r in done.items():
        if r['cache_identity_sha256']!=cache_key(mapping[rid],config) or r['prompt_sha256']!=mapping[rid]['prompt_sha256']:
            raise ValueError('Response identity changed')
        if r.get('error') is None:
            from .run import extract_json
            if extract_json(r['raw_response'])!=r['prediction']:raise ValueError('Parsed prediction differs from raw response')
            tensor_valid(r['usage']['text_input_ids'])
            if r['usage']['text_input_ids']!=tokens[rid]['text_input_ids'] or r['usage']['input_tokens']!=tokens[rid]['text_tokens']:
                raise ValueError('Actual text tokens differ from CPU preflight')
            if r['usage'].get('input_truncation') is not False:raise ValueError('Unverified text truncation')
            transport=mapping[rid].get('transport')
            if transport:
                check_observed(r['usage'],transport);tensor_valid(r['usage']['adapter_feature'])
                if r['usage']['adapter_feature']['shape']!=[1,256,4096] or r['usage'].get('structure_tokens')!=256:
                    raise ValueError('Adapter shape/token count differs')
            elif r['usage'].get('structure_tokens')!=0 or any(k in r['usage'] for k in ('actual_encoder_inputs','encoder_feature_sha256','adapter_feature','pdb_sha256')):
                raise ValueError('Sequence-only input included structure')
    return done


def check_runtime_session(runtime,root,config):
    meta=runtime['backend'];assets=load(root/'native_assets_expected.json')['files']
    required={'model_class':'native_Prot2Chat_Llama_8B_9ProteinMPNN_adapter','dtype':'torch.float32',
        'git_commit':'c6817c855cdae60074577425e4733f3219c634c2','hf_revision':'4fc1786068e775cb1bf176521932ab42c55724f2'}
    if any(meta.get(k)!=v for k,v in required.items()):raise ValueError('Runtime native architecture/revision/precision differs')
    for field,rel in [('demo_source_sha256','upstream/prot2chat/demo.py'),('preprocess_source_sha256','upstream/prot2chat/preprocess.py')]:
        if meta.get(field)!=assets[rel]['sha256']:raise ValueError('Runtime author source differs')
    if not all(meta.get(k) for k in ('torch','transformers','peft')):raise ValueError('Runtime software versions missing')
    if runtime.get('packet_lock_sha256')!=config['packet_lock_sha256'] or runtime.get('config_identity_sha256')!=digest(config):
        raise ValueError('Runtime packet/config identity differs')
    if not str(runtime.get('job_id','')).isdigit() or not runtime.get('parameter_devices') or any(not d.startswith('cuda') for d in runtime['parameter_devices']):
        raise ValueError('Runtime allocated GPU evidence missing')


def check_runtime(runtime,root,config):
    check_runtime_session(runtime,root,config)
    sessions=runtime['sessions']
    if not sessions or len({s['session_id'] for s in sessions})!=len(sessions):raise ValueError('Runtime sessions missing/duplicated')
    if sessions[-1]['session_id']!=runtime['session_id']:raise ValueError('Runtime latest session differs')
    for session in sessions:
        check_runtime_session(session,root,config)
        if session['session_id']!=digest({k:v for k,v in session.items() if k!='session_id'}):raise ValueError('Runtime session identity differs')


def check_sessions(records,audit,runtime):
    sessions={s['session_id']:s for s in runtime['sessions']}
    for record in list(records)+audit['structures']:
        sid=record['session_id']
        if sid not in sessions or record['slurm_job_id']!=sessions[sid]['job_id']:raise ValueError('Record lacks matching GPU session provenance')


def execute(root,assets,wall_seconds,backend_factory=None):
    root=Path(root).resolve();assets=Path(assets).resolve();spec,mapping=verify(root);run=spec['runs'][NAME]
    started=time.monotonic();deadline=started+wall_seconds
    pre=check_preflight(root,assets)
    config=configuration(root,spec);directory=root/'runs'/NAME;directory.mkdir(parents=True,exist_ok=True);cp=directory/'run_config.json'
    if cp.exists() and load(cp)!=config:raise ValueError('Resume config changed')
    dump(cp,config);rp=directory/'responses.jsonl';old=read_jsonl(rp) if rp.exists() else []
    done=check_responses(mapping,config,old,pre)
    audit_path=directory/'encoder_audit.json'
    audit=load(audit_path) if audit_path.exists() else {'structures':[],'completed':False,'inputs_sha256':sha256(root/'encoder_audit_inputs.json'),'expected_distinct_structures':10}
    audit_complete=check_audit(root,audit)
    previous=load(directory/'runtime.json') if (directory/'runtime.json').exists() else None
    if previous:
        check_runtime(previous,root,config);check_sessions(old,audit,previous)
    elif old or audit['structures']:raise ValueError('Existing attempts have no runtime provenance')
    if len(done)==len(mapping) and audit_complete and audit['completed']:
        report={'completed':True,'attempt_records':len(done),'selected_requests':len(mapping),'responses_sha256':sha256(rp),'config_sha256':sha256(cp),'encoder_audit_sha256':sha256(audit_path),'runtime_sha256':sha256(directory/'runtime.json'),'ten_structure_requirement_satisfied':True}
        dump(directory/'completion.json',report);return report
    if wall_seconds<=0:raise ValueError('Positive runtime budget required')
    if backend_factory is None:
        from .week3_native_backend_20261029 import NativeBase
        backend_factory=NativeBase
    backend=backend_factory(SimpleNamespace(prot2chat_root=str(assets),max_input_tokens=4096,max_new_tokens=512))
    session={'backend':backend.metadata,'job_id':os.environ.get('SLURM_JOB_ID'),**device_metadata(backend.model),'human_signatures':0,'packet_lock_sha256':config['packet_lock_sha256'],'config_sha256':sha256(cp),'config_identity_sha256':digest(config),'started_at_utc':stamp()}
    session['session_id']=digest(session)
    if previous:
        if previous['backend']!=session['backend']:raise ValueError('Native software/model metadata changed during resume')
    runtime={**session,'sessions':(previous['sessions'] if previous else [])+[session]}
    check_runtime(runtime,root,config);dump(directory/'runtime.json',runtime)
    audited={x['input']['transport']['pdb_sha256'] for x in audit['structures']}
    for item in load(root/'encoder_audit_inputs.json')['structures']:
        if item['transport']['pdb_sha256'] in audited:continue
        if time.monotonic()>=deadline:break
        observations={condition:backend.audit_structure(tr) for condition,tr in item['variants'].items()}
        observations['repeat']=backend.audit_structure(item['transport'])
        audit['structures'].append({'input':item,'observations':observations,'session_id':session['session_id'],'slurm_job_id':session['job_id']})
        check_audit(root,audit);dump(audit_path,audit)
        print('ENCODER_AUDIT',len(audit['structures']),'/ 10',flush=True)
    audit['completed']=len(audit['structures'])==10
    check_audit(root,audit);dump(audit_path,audit)
    from .run import extract_json
    with rp.open('a',encoding='utf-8') as f:
        for rid in run['request_ids']:
            if rid in done:continue
            if time.monotonic()>=deadline:break
            row=mapping[rid];begin=time.monotonic();raw=None;usage={};pred=None;error=None
            try:
                raw,usage=backend(row['prompt'],row.get('transport'));pred=extract_json(raw)
                json.dumps({'prediction':pred,'usage':usage},allow_nan=False)
            except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)};pred=None
            record={'request_id':rid,'prompt_sha256':row['prompt_sha256'],'cache_identity_sha256':cache_key(row,config),'prediction':pred,'raw_response':raw,'usage':usage,'error':error,'elapsed_seconds':time.monotonic()-begin,'completed_at_utc':stamp(),'session_id':session['session_id'],'slurm_job_id':session['job_id']}
            f.write(json.dumps(record,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno());done[rid]=record
            print(NAME,len(done),'/',len(run['request_ids']),flush=True)
            if error and error['type'] not in ('ValueError','JSONDecodeError'):break
    check_responses(mapping,config,list(done.values()),pre)
    finished=len(done)==len(run['request_ids']) and audit['completed']
    report={'completed':finished,'selected_requests':len(run['request_ids']),'attempt_records':len(done),'responses_sha256':sha256(rp),'config_sha256':sha256(cp),'encoder_audit_sha256':sha256(audit_path),'runtime_sha256':sha256(directory/'runtime.json'),'ten_structure_requirement_satisfied':audit['completed'],'stop_reason':'complete' if finished else 'budget_or_error'}
    dump(directory/('completion.json' if finished else 'progress.json'),report)
    return report


def import_results(packet,archive,manifest,output,observed_sha256):
    """Local importer: only after byte hashes, frozen identity, hooks and inventory validation."""
    packet=Path(packet).resolve();archive=Path(archive);output=Path(output)
    spec,mapping=verify(packet);meta=load(manifest)
    if (observed_sha256!=sha256(archive) or meta['archive_sha256']!=observed_sha256 or meta['bytes']!=archive.stat().st_size
        or meta['packet_lock_sha256']!=sha256(packet/'packet.lock.json')):raise ValueError('Returned archive identity differs')
    prefix=f'runs/{NAME}/';allowed={'run_config.json','preflight.json','runtime.json','responses.jsonl','encoder_audit.json','completion.json','progress.json'}
    with ZipFile(archive) as z:
        infos=z.infolist();names=[i.filename for i in infos]
        if len(names)!=len(set(names)) or set(names)!=set(meta['files']) or sum(i.file_size for i in infos)>128*1024**2:raise ValueError('Archive inventory differs')
        for name in names:
            if '\\' in name or ':' in name:raise ValueError('Unsafe archive member')
            if not ((name.startswith(prefix) and name[len(prefix):] in allowed) or (name.startswith('accounting') and '/' not in name and name.endswith('.json'))):raise ValueError('Unexpected archive member')
        content={name:z.read(name) for name in names}
    for name,data in content.items():
        if hashlib.sha256(data).hexdigest()!=meta['files'][name]:raise ValueError('Returned member hash differs')
    def get(name):return json.loads(content[prefix+name])
    config=get('run_config.json')
    if config!=configuration(packet,spec):raise ValueError('Returned run configuration differs')
    records=[json.loads(line) for line in content[prefix+'responses.jsonl'].splitlines() if line.strip()]
    pre=get('preflight.json');runtime=get('runtime.json')
    check_runtime(runtime,packet,config)
    if runtime['config_sha256']!=meta['files'][prefix+'run_config.json']:raise ValueError('Runtime config file hash differs')
    done=check_responses(mapping,config,records,pre)
    audit=get('encoder_audit.json');audit_complete=check_audit(packet,audit)
    check_sessions(records,audit,runtime)
    completion=get('completion.json') if prefix+'completion.json' in content else get('progress.json')
    if (completion['responses_sha256']!=meta['files'][prefix+'responses.jsonl']
        or completion['config_sha256']!=meta['files'][prefix+'run_config.json']
        or completion['encoder_audit_sha256']!=meta['files'][prefix+'encoder_audit.json']
        or completion['runtime_sha256']!=meta['files'][prefix+'runtime.json']):raise ValueError('Completion artifact hashes differ')
    complete=completion['completed']
    if complete and (len(done)!=len(mapping) or not audit_complete or not audit['completed']):raise ValueError('Incomplete result claims completion')
    if pre['packet_lock_sha256']!=meta['packet_lock_sha256'] or pre['assets_manifest_sha256']!=config['assets_manifest_sha256'] or not pre['no_truncation'] or not pre['assets_verified'] or pre['max_observed']>4096:
        raise ValueError('Returned CPU preflight identity differs')
    frozen=ROOT/'experiments/prot2chat_native_v1'
    if sha256(frozen/'requests.jsonl')!=spec['source_legacy_request_sha256'] or sha256(frozen/'targets_private.jsonl')!=spec['source_legacy_target_sha256']:raise ValueError('Local frozen targets/request identity differs')
    oldtargets=read_jsonl(frozen/'targets_private.jsonl')
    bykey={(r['question_id'],r['state'],r['variant']):r for r in oldtargets}
    from .paper_evaluate import summarize
    scores={}
    for condition in CONDITIONS:
        targets=[];responses=[]
        for row in mapping.values():
            if row['condition']!=condition:continue
            state=('B' if row['state']=='A' else 'A') if condition=='native_replaced' else row['state']
            oldvariant='sequence_only' if condition=='sequence_only' else 'native_structure'
            original=bykey[(row['question_id'],state,oldvariant)]
            target={**original,**{k:row[k] for k in ('request_id','prompt_sha256','state','question_id','pair_id')},'homology_component_id':row['sequence_group_id'],'dependency_group_id':row['sequence_group_id']}
            if condition=='native_anonymized':target['atom_pair']=[x.replace('chain_1','chain_q') for x in target['atom_pair']]
            targets.append(target)
            if row['request_id'] in done:responses.append(done[row['request_id']])
        scores[condition]=summarize(targets,responses,complete)
    technical=sum(s.get('technical_failure_count',0) for s in scores.values())
    report={'schema':'week3_native_import_v1','status':'completed' if complete else 'incomplete','interface_acceptance':'passed' if complete and not technical else 'needs_review','technical_failures':technical,'archive_sha256':meta['archive_sha256'],'audit_completed':audit_complete,'real_audited_structures':len(audit['structures']),'scored_development_pairs':1,'primary_paper_result':False,'scope':'Development pipeline diagnostic only; ten encoder audit structures do not increase QA sample size.','metrics':scores,'pocket_status':'not_evaluated','human_signatures':0}
    if output.exists():raise ValueError('Import destination exists; preserve evidence')
    output.mkdir(parents=True)
    for name,data in content.items():
        path=output/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    dump(output/'import_report.json',report)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('build','verify','preflight','execute','export','import'))
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--assets',type=Path);p.add_argument('--wall-seconds',type=int,default=780)
    p.add_argument('--candidates',type=Path);p.add_argument('--output',type=Path);p.add_argument('--archive',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--observed-sha256');a=p.parse_args()
    if a.action=='build':build(a.candidates,a.output)
    elif a.action=='verify':print(verify(a.root)[0]['schema'])
    elif a.action=='preflight':print(json.dumps(preflight(a.root,a.assets)))
    elif a.action=='export':export(a.root)
    elif a.action=='import':print(json.dumps(import_results(a.root,a.archive,a.manifest,a.output,a.observed_sha256)))
    else:
        try:execute(a.root,a.assets,a.wall_seconds)
        finally:export(a.root)

if __name__=='__main__':main()
