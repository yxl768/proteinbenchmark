"""Execute the geometry specified by the actual serialized model inputs before inference."""
import json,math
import numpy as np
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from conformation_grounding.week2_pocket import RADII,fit
from evaluation.pocket_composite_20261110 import grid
from evaluation.pocket_qa_packet_20261114 import EXP

def decode(prompt):
    lines=prompt.splitlines();begin=next(i for i,x in enumerate(lines) if x.startswith('{"patches"'))
    info=json.loads(lines[begin]);queries=json.loads(next(x.split('=',1)[1] for x in lines if x.startswith('Query_locations_milliangstrom=')))
    anchors=json.loads(next(x.split('=',1)[1] for x in lines if x.startswith('Alignment_CA_positions=')))
    blocks=prompt.split('\nSTATE ')[1:];states={}
    for block in blocks:
        rows=block.splitlines();label=rows[0]
        ca=json.loads(next(x.split('=',1)[1] for x in rows if x.startswith('CA_rows=')))
        ops=json.loads(next(x.split('=',1)[1] for x in rows if x.startswith('Assembly_operators=')))
        atomlines=rows[rows.index('Atoms:')+1:]
        xyz=np.array([list(map(int,x.split()[1:])) for x in atomlines])/1000
        radii=np.array([RADII[x.split()[0]] for x in atomlines])
        env={}
        for name,operators in ops.items():
            env[name]=(np.vstack([xyz@np.array(o['rotation'])+o['translation'] for o in operators]),np.tile(radii,len(operators)))
        states[label]=dict(xyz=xyz,radii=radii,ca={int(k):xyz[v-1] for k,v in ca.items()},env=env)
    assert set(states)=={'A','B'}
    return info,np.array(queries)/1000,anchors,states

def main():
    targets={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
    result=[];measures=[];grid_calls=0
    for req in read_jsonl(EXP/'requests.jsonl'):
        if req['condition'] not in ('full_atoms','se3_full_atoms'):continue
        info,points,anchors,states=decode(req['prompt']);truth=targets[req['request_id']]['expected'];reference=info['site_reference'];moving='B' if reference=='A' else 'A'
        aperture={k:math.dist(*[np.mean([s['ca'][p] for p in patch],axis=0) for patch in info['patches']]) for k,s in states.items()}
        assert all(abs(aperture[k]-truth['aperture_'+k])<1e-7 for k in states)
        conditions={};cache={};ms=[]
        for alignment,positions in anchors.items():
            rot,tr,_=fit(np.array([states[reference]['ca'][i] for i in positions]),np.array([states[moving]['ca'][i] for i in positions]))
            for side,s in states.items():
                for env,(xyz,radii) in s['env'].items():
                    xx=xyz if side==reference else xyz@rot+tr
                    for spacing in (.5,.75):
                        for probe in (1.2,1.4,1.6):
                            key=(xx.tobytes(),radii.tobytes(),spacing,probe)
                            if key not in cache:
                                cache[key]=grid(xx,radii,points,spacing,probe,mc);grid_calls+=1
                            conditions[side,alignment,env,spacing,probe]=cache[key]
            for ae in states['A']['env']:
                for be in states['B']['env']:
                    if (ae=='chain')!=(be=='chain'):continue
                    for spacing in (.5,.75):
                        for probe in (1.2,1.4,1.6):
                            a,b=[conditions[s,alignment,e,spacing,probe] for s,e in [('A',ae),('B',be)]]
                            m=dict(request_id=req['request_id'],alignment=alignment,A_env=ae,B_env=be,spacing=spacing,probe=probe,A=a,B=b)
                            ms.append(m)
        sign=1 if aperture['B']>aperture['A'] else -1
        for m in ms:
            a,b=m['A'],m['B'];delta=b['connected_A3']-a['connected_A3']
            assert all(sign*x>0 for x in (delta,len(b['endpoints'])-len(a['endpoints']),b['mc_free_A3']-a['mc_free_A3']))
            if m['spacing']==.5 and m['probe']==1.4:assert sign*delta>=50 and abs(delta)/max(a['connected_A3'],b['connected_A3'])>=.2
        primary={s:conditions[s,'local_anchor','chain',.5,1.4] for s in states}
        for s,v in primary.items():
            assert abs(v['connected_A3']-truth['volume_'+s])<=max(1,.02*truth['volume_'+s])
            assert len(v['endpoints'])==truth['reachable_'+s]
        assert abs(aperture['A']-aperture['B'])>.5
        assert truth['more_open']==('B' if sign==1 else 'A')
        result.append(dict(request_id=req['request_id'],condition=req['condition'],group=req['group'],passed=True,
            prompt_sha256=req['prompt_sha256'],aperture=aperture,primary=primary,conditions=len(ms)))
        measures+=ms
        out=ROOT/'review/remaining_tasks_20261114/pocket_qa_input_audit'
        write_jsonl(out/'cases.jsonl',result);write_jsonl(out/'measurements.jsonl',measures)
        print('SERIALIZED_INPUT_AUDIT',req['condition'],req['pair_id'],'passed',flush=True)
    assert len(result)==6
    dump(out/'summary.json',dict(passed=True,raw_requests=6,grid_calls=grid_calls,geometry_conditions=len(measures),
        requests_sha256=sha256(EXP/'requests.jsonl'),code_sha256=sha256(__file__),
        note='Reconstructed all geometry from text actually sent to the LLM, including each assembly copy and the SE(3) control. Labels and primary numeric targets agree; no cropping or truncation.'))

if __name__=='__main__':main()
