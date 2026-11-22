"""Geometry tools use only model-visible coordinate tables, never private labels."""
import math

def centroid_distance(data,state):
    if state not in ('A','B'):raise ValueError('state must be A or B')
    s=data[state];xyz=s['coordinates'];patches=s['query_patches']
    if xyz is None:raise ValueError('missing coordinates')
    assert len(patches)==2 and all(patches)
    centers=[]
    for patch in patches:
        assert len(patch)==len(set(patch))
        points=[xyz[a] for a in patch]
        assert all(len(v)==3 and all(type(x) in (int,float) and math.isfinite(x) for x in v) for v in points)
        centers.append([math.fsum(p[i] for p in points)/len(points) for i in range(3)])
    return dict(state=state,distance=math.dist(*centers),witness=patches)

def fixed_workflow(data):
    a,b=[centroid_distance(data,s) for s in ('A','B')]
    delta=b['distance']-a['distance']
    answer=dict(change='increased' if delta>.5 else 'decreased' if delta<-.5 else 'stable',
                distance_A=a['distance'],distance_B=b['distance'],witness_A=a['witness'],witness_B=b['witness'])
    return answer,[dict(tool='centroid_distance',state=r['state'],result=r) for r in (a,b)]

AGENT_INSTRUCTION=('You may use the tool centroid_distance, which calculates the specified patch-centroid distance from the supplied coordinate table. '
 'On a turn, return either exactly {"tool":"centroid_distance","state":"A"} (or state B), or the final answer JSON required by the question. '
 'Only one tool call is allowed per turn, with at most three tool calls total and four generation turns. '
 'Tool calls are optional; you must select them yourself. Do not invent tool outputs. After the last permitted call return the final answer.\n')
