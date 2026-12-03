import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

def move_input(data,motion=True,renumber=True):
    result=copy.deepcopy(data)
    for side,s in result.items():
        mapping={a:('chain_7:'+str(int(a.split(':')[1])+503)+':CA' if renumber else a) for a in s['query_atoms']}
        s['coordinates']={mapping[k]:([round(-v[1]+11,4),round(v[0]-7,4),round(v[2]+3,4)] if motion else v) for k,v in s['coordinates'].items()}
        s['query_atoms']=[mapping[a] for a in s['query_atoms']]
    return result
