"""Create a readable finite remainder sweep while preserving earlier frozen scripts."""
from conformation_grounding.io import ROOT

def render_source(text):
    substitutions={
        'Pre-frozen next 48 sequence-matched pairs per sampling key; unchanged strict geometry.':'Pre-frozen entire remaining exact-sequence pair list; unchanged strict geometry.',
        "pocket_next48'":"pocket_remainder'",
        'Select ranks17 through64 (up to48 new unordered pairs/key), excluding all earlier pairs.':'Select all ranks65 onward per key, excluding the earlier first64 pairs/key.',
        "selected=sorted([r for vv in ordered.values() for r in vv[16:64]],key=lambda r:r['sampling_sha256'])":
            "previous48=sorted([r for vv in ordered.values() for r in vv[16:64]],key=lambda r:r['sampling_sha256'])\n    assert previous48==load(ROOT/'experiments/remaining_tasks_20261114/pocket_next48/candidates.json')\n    selected=sorted([r for vv in ordered.values() for r in vv[64:]],key=lambda r:r['sampling_sha256'])",
        'len(selected)==838 and len({r[\'uniprot_id\'] for r in selected})==29':'len(selected)==10909 and len({r[\'uniprot_id\'] for r in selected})==13',
        'sampling_keys=29':'sampling_keys=13',
        'previously_screened=len(first)':'previously_screened=len(first)+len(previous48)',
        "source='Frozen next48/key exact-sequence extension'":"source='Frozen finite remainder after first64/key exact-sequence extension'",
        "'FROZEN_NEXT48'":"'FROZEN_REMAINDER'",
        "'NEXT48'":"'REMAINDER'",
        "rows.append(row);write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'sensitivity.jsonl',ms)":
            "rows.append(row)\n        if len(rows)%20==0 or len(rows)==len(selected):\n            write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'sensitivity.jsonl',ms)",
        "protocol=dict(date='2026-11-14',source_sha256":
            "protocol=dict(date='2026-11-14',analysis_code_sha256=sha256(__file__),source_sha256",
    }
    for before,after in substitutions.items():
        assert before in text,before
        text=text.replace(before,after)
    return text


def main():
    old=ROOT/'evaluation/pocket_sequence_next48_20261114.py'
    text=render_source(old.read_text(encoding='utf8'))
    dest=ROOT/'evaluation/pocket_sequence_remainder_20261114.py'
    if dest.exists():assert dest.read_text(encoding='utf8')==text
    else:dest.write_text(text,encoding='utf8',newline='\n')
    print(dest)

if __name__=='__main__':main()
