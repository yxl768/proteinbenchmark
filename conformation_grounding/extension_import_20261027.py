"""Authenticate new extension exports, then score locally against frozen truths."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from .io import ROOT, dump, load, read_jsonl, sha256
from .extension_runner_20261027 import verify, cache_key
from .paper_evaluate import evaluate, summarize, unscored
from .paper_protocol import verify_plan

PLAN=ROOT/'experiments/paper_core_v2_20261026'


def native_score(packet, run):
    spec,mapping=verify(packet);config=load(run/'run_config.json')
    selected=[mapping[rid] for rid in config['selected_request_ids']]
    references={(r['question_id'],r['state'],r['condition']):r for r in read_jsonl(PLAN/'contact_targets_evaluator_only.jsonl')}
    legacy={r['request_id']:r for r in read_jsonl(ROOT/'experiments/prot2chat_native_v1/targets_private.jsonl')}
    targets=[]
    for row in selected:
        if row['pool']=='legacy_development':
            target={**legacy[row['request_id']],'homology_component_id':'legacy_pair_0030','dependency_group_id':'legacy_pair_0030'}
        else:
            state=('B' if row['state']=='A' else 'A') if row['condition']=='native_replaced' else row['state']
            condition='sequence_only' if row['condition']=='sequence_only' else 'coordinates'
            target=references[(row['question_id'],state,condition)]
        targets.append({**target,'request_id':row['request_id'],'prompt_sha256':row['prompt_sha256'],
                        'condition':row['condition'],'state':row['state'],'pool':row['pool']})
    responses=read_jsonl(run/'responses.jsonl') if (run/'responses.jsonl').exists() else []
    complete=(run/'completion.json').exists() and load(run/'completion.json')['completed']
    results={}
    for condition in config['conditions']:
        ts=[r for r in targets if r['condition']==condition];ids={r['request_id'] for r in ts}
        metric=summarize(ts,[r for r in responses if r['request_id'] in ids],complete,condition=='sequence_only')
        metric['eligible_for_primary_result_table']=False
        metric['scope']='native-compatible subset; full backbone; not a visibility-matched ranking'
        results[condition]=metric
    results['pocket_opening']=unscored('not_evaluated','NO_VALIDATED_GROUND_TRUTH')
    return {'results':results,'pool':config['pool'],'coverage_file':'experiments/native_extension_20261027/summary.json'}


def import_results(packet,archive,manifest,observed_sha,output):
    packet,archive,manifest,output=map(Path,(packet,archive,manifest,output));output=output.resolve()
    if output.exists() or not output.is_relative_to(ROOT/'review'):raise ValueError('Use a new workspace review destination')
    spec,mapping=verify(packet);meta=load(manifest)
    if len(observed_sha)!=64 or sha256(archive)!=observed_sha or meta['archive_sha256']!=observed_sha or archive.stat().st_size!=meta['bytes']:
        raise ValueError('Archive differs from independently observed cluster digest')
    if meta['packet_lock_sha256']!=sha256(packet/'packet.lock.json'):raise ValueError('Packet identity differs')
    data={};allowed={'run_config.json','responses.jsonl','completion.json','progress.json','runtime.json','preflight.json'}
    with ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names)!=set(meta['files']):raise ValueError('Archive inventory differs')
        if sum(i.file_size for i in z.infolist())>150_000_000:raise ValueError('Unexpected export size')
        for name in names:
            parts=Path(name).parts
            valid=(len(parts)==3 and parts[0]=='runs' and parts[1] in spec['runs'] and parts[2] in allowed) or name in ('accounting_before.json','accounting_after.json')
            if not valid or not (output/name).resolve().is_relative_to(output):raise ValueError('Unexpected archive path')
            value=z.read(name)
            if hashlib.sha256(value).hexdigest()!=meta['files'][name]:raise ValueError('Archive member digest differs')
            data[name]=value
    configured=[]
    for name,declared in spec['runs'].items():
        prefix='runs/'+name+'/'
        if prefix+'run_config.json' not in data:
            if any(p.startswith(prefix) for p in data):raise ValueError('Results without configuration')
            continue
        c=json.loads(data[prefix+'run_config.json']);configured.append(name)
        if c['selected_request_ids']!=declared['request_ids'] or c['pool']!=declared['pool'] or c['conditions']!=declared['conditions']:
            raise ValueError('Frozen selection differs')
        if c['max_input_tokens']!=4096 or c['max_new_tokens']!=512:raise ValueError('Generation limits differ')
        native=c['backend']=='prot2chat'
        if native:
            if c['packet_sha256']!=meta['packet_lock_sha256'] or c['assets_manifest_sha256']!=sha256(packet/'native_assets_expected.json') or c['do_sample'] is not False or c['dtype']!='float32':raise ValueError('Native identity differs')
        else:
            expected=load(packet/declared['checkpoint_manifest'])['files']
            identity=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
            pre=json.loads(data[prefix+'preflight.json'])
            if c['backend']!='hf' or c['revision']!=identity or pre['checkpoint']['files']!=expected or c['packet_lock_sha256']!=meta['packet_lock_sha256'] or c['thinking'] is not False:
                raise ValueError('Text checkpoint or inference identity differs')
        response_bytes=data.get(prefix+'responses.jsonl',b'');seen=set()
        for line in response_bytes.decode('utf8').splitlines():
            r=json.loads(line);rid=r['request_id']
            if rid in seen or rid not in set(declared['request_ids']):raise ValueError('Duplicate/unselected response')
            seen.add(rid);request=mapping[rid]
            if r['prompt_sha256']!=request['prompt_sha256'] or r['cache_identity_sha256']!=cache_key(request,c):raise ValueError('Response identity differs')
            if native and not r.get('error'):
                tr=request.get('transport');u=r['usage']
                if tr and (u['encoder_input_sha256']!=tr['pdb_sha256'] or u['encoder_feature_shape']!=[1,tr['sequence_length'],1152] or len(u['encoder_feature_sha256'])!=64):raise ValueError('Native tensor audit differs')
                if not tr and u['structure_tokens']!=0:raise ValueError('Sequence control contains structure')
        if prefix+'completion.json' in data:
            done=json.loads(data[prefix+'completion.json'])
            if done['completed'] is not True or seen!=set(declared['request_ids']) or done['selected_requests']!=len(seen) or done['attempt_records']!=len(seen):raise ValueError('Incomplete run marked complete')
            if done['responses_sha256']!=hashlib.sha256(response_bytes).hexdigest() or done['config_sha256']!=hashlib.sha256(data[prefix+'run_config.json']).hexdigest():raise ValueError('Completion hashes differ')
    verify_plan(PLAN)
    output.mkdir(parents=True)
    for name,value in data.items():
        p=output/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value)
    reports={}
    for name in configured:
        run=output/'runs'/name;c=load(run/'run_config.json')
        report=native_score(packet,run) if c['backend']=='prot2chat' else evaluate(PLAN,run)
        dump(output/'scored'/name/'metrics.json',report);reports[name]=report
    dump(output/'import_receipt.json',{'archive_sha256':observed_sha,'packet_lock_sha256':meta['packet_lock_sha256'],
         'verified_runs':configured,'raw_responses_preserved':True,'scoring_recomputed_locally':True})
    return reports


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('packet','archive','manifest','output'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--observed-sha256',required=True);a=p.parse_args()
    print(json.dumps(import_results(a.packet,a.archive,a.manifest,a.observed_sha256,a.output),ensure_ascii=False))
