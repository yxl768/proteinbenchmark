"""Development-only geometric audit panels; not human expert approval."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .geometry import read_chain
from .io import ROOT, load, read_jsonl, sha256, dump
from .gating import DIRECTORY, verified_lock

def main():
    verified_lock(DIRECTORY, 'dataset.lock.json')
    rows = read_jsonl(DIRECTORY/'source_audit.jsonl')
    selected = ['moda_gate','potf_proximal_gate','liv_cleft_centroids','mbp_upper_marker']
    fig = plt.figure(figsize=(15,8.2), layout='constrained')
    fig.suptitle('Gate-distance development audit: CA geometry only\nLiterature gates | cleft / auxiliary markers; no human approval', fontsize=16)
    audits = []
    for col, name in enumerate(selected):
        row = next(r for r in rows if r['definition']['id'] == name)
        entry = next(r for r in read_jsonl(ROOT/row['dataset_root']/'data_manifest/pilot_manifest.jsonl') if r['pair_id'] == row['pair_id'])
        parsed = {}
        for state in ('A','B'):
            path = ROOT/row['dataset_root']/entry['raw_'+state]
            assert sha256(path) == entry['raw_sha256_'+state]
            parsed[state] = read_chain(path, entry['metadata_'+state]['reference'])['coords']
        common = sorted(set(parsed['A']) & set(parsed['B']))
        a, b = (np.stack([parsed[s][p] for p in common]) for s in ('A','B'))
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((b-cb).T@(a-ca))
        correction = np.eye(3); correction[-1,-1] = np.linalg.det(u@vt)
        rotation = u@correction@vt
        aligned = {'A': {p:v-ca for p,v in parsed['A'].items()},
                   'B': {p:(v-cb)@rotation for p,v in parsed['B'].items()}}
        bound = max(np.max(np.abs(v)) for coords in aligned.values() for v in coords.values())*1.05
        for i, state in enumerate(('A','B')):
            ax = fig.add_subplot(2,4,i*4+col+1, projection='3d')
            coords = aligned[state]
            positions = sorted(coords)
            for j in range(len(positions)-1):
                p,q = positions[j:j+2]
                if q == p+1:
                    points = np.stack([coords[p],coords[q]])
                    ax.plot(*points.T, color='#b5bdc7', alpha=.65, linewidth=.7)
            centers = []
            for group, color in zip(row['truth']['groups_positions'], ['#006d77','#d62828']):
                points = np.stack([coords[p] for p in group]); centers.append(points.mean(0))
                ax.scatter(*points.T, color=color, s=42, depthshade=False)
                for p in group:
                    ax.text(*coords[p], str(p), fontsize=8, color=color)
            ax.plot(*np.stack(centers).T, color='#382e69', linewidth=2, linestyle='--')
            distance = float(np.linalg.norm(centers[0]-centers[1]))
            assert abs(distance-row['truth']['distances'][state]) < 1e-6
            for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim): set_lim(-bound, bound)
            ax.set_box_aspect((1,1,1)); ax.set_axis_off(); ax.view_init(elev=22, azim=35)
            title = name.replace('_',' ') if i == 0 else row['definition']['tier'].replace('_',' ')
            ax.set_title(f'{title}\nState {state}: {distance:.3f} A', fontsize=11)
        audits.append({'question_id':row['truth']['question_id'], 'display_alignment':'B rigidly aligned to A common CA; no change to distance truth',
                       'full_sequence_positions_shown': row['truth']['groups_positions'], 'source': row['source']})
    out = ROOT/'review/gating_distance_dev_v1'; out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'geometry_panels.png', dpi=150); plt.close(fig)
    dump(out/'figure_audit.json', {'panels': audits, 'human_approved': 0, 'figure_sha256':sha256(out/'geometry_panels.png')})
    print(out/'geometry_panels.png')

if __name__ == '__main__': main()
