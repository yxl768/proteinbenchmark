"""Return only observable state measurements. No access to labels or earlier results."""
import json
import numpy as np
from geometry_kernel import parse_atoms,grid_metrics


def measure_state(request, state):
    if state not in ('A','B'):
        raise ValueError('Unknown state')
    prompt=request['prompt']
    null=dict(aperture=None,volume=None,reachable=None)
    if 'Only full amino acid sequences are available.' in prompt:
        return dict(state=state,**null)
    lines=[s for s in prompt.splitlines() if s.startswith('Primary=')]
    if lines:
        line,=lines
        value=json.loads(line.split('=',1)[1]).get(state)
        return dict(state=state,**(value if value is not None else null))
    meta,query,states=parse_atoms(prompt)
    target=states[state]
    patches=[np.asarray([target['ca'][p] for p in patch]).mean(axis=0) for patch in meta['patches']]
    aperture=float(np.linalg.norm(patches[0]-patches[1]))
    coords=target['xyz']
    if state!=meta['site_reference']:
        anchors=meta['local_anchor_CA_positions']
        ref=np.asarray([states[meta['site_reference']]['ca'][p] for p in anchors])
        mov=np.asarray([target['ca'][p] for p in anchors])
        u,_,vt=np.linalg.svd((mov-mov.mean(axis=0)).T@(ref-ref.mean(axis=0)))
        flip=np.eye(3)
        flip[-1,-1]=np.linalg.det(u@vt)
        rot=u@flip@vt
        shift=ref.mean(axis=0)-mov.mean(axis=0)@rot
        coords=coords@rot+shift
    volume,reachable,_=grid_metrics(coords,target['elements'],query)
    return dict(state=state,aperture=round(aperture,3),volume=round(float(volume),3),reachable=int(reachable))
