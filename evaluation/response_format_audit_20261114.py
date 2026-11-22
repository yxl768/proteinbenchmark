"""Describe raw-output formatting without repairing, stripping or rescoring answers."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import dump,sha256
from evaluation.supplementary_metrics_20261113 import strict_object

def main(archives,out,cap):
    rows=[];sources=[]
    for archive in archives:
        sources.append(dict(path=str(archive),sha256=sha256(archive)))
        with ZipFile(archive) as z:
            for name in z.namelist():
                if '/responses/' not in name or not name.endswith('.json'):continue
                r=json.loads(z.read(name));text=r['raw_response'];valid=True
                try:strict_object(text)
                except (TypeError,ValueError):valid=False
                if valid:kind='strict_json_object'
                elif not text.strip():kind='empty'
                elif text.lstrip().startswith('```'):kind='leading_markdown_fence'
                elif text.lstrip().startswith('{'):kind='malformed_or_nonfinite_object_or_trailing_text'
                else:kind='nonobject_or_prefixed_text'
                rows.append(dict(request_id=r['request_id'],task=r.get('task','E6_CA_contact'),condition=r['condition'],arm=r.get('arm'),checkpoint=r.get('checkpoint'),
                    format=kind,output_tokens=r['output_tokens'],at_output_limit=r['output_tokens']>=cap,archive_member=name))
    groups=defaultdict(list)
    for r in rows:groups[(r['task'],r['arm'],r['checkpoint'],r['condition'])].append(r)
    result=dict(answers=len(rows),cap=cap,sources=sources,scope='Raw format taxonomy only. No removal of code fences, no replacement of the frozen parser and no change to scores or denominators.',
        by_condition=[dict(task=k[0],arm=k[1],checkpoint=k[2],condition=k[3],answers=len(rr),formats=dict(Counter(r['format'] for r in rr)),
            at_output_limit=sum(r['at_output_limit'] for r in rr),max_output_tokens=max(r['output_tokens'] for r in rr)) for k,rr in sorted(groups.items(),key=lambda x:str(x[0]))],
        script_sha256=sha256(__file__))
    dump(out,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archives',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True);p.add_argument('--cap',type=int,required=True)
    a=p.parse_args();r=main(a.archives,a.output,a.cap);print(dict(answers=r['answers'],conditions=len(r['by_condition'])))
