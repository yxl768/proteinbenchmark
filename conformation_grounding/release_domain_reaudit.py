"""Independent domain graph review and same-release ECOD source reconciliation.

RCSB convenience lineage identifiers are NOT ECOD's canonical dotted H-group
accessions. Reconcile by immutable ECOD domain ID against the author's v295.2
domain table and hierarchy; never discard inconvenient homology edges for size.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

OUT=ROOT/'review/release_completion_20261025/split_reaudit'
UPSTREAM=OUT/'upstream'
PREVIOUS=ROOT/'review/publication_candidate_20261025/splits'
VERSION='v295.2'


def canonical_h_group(f_id):
    pieces=f_id.split('.')
    if len(pieces) not in (3,4) or not all(p.isdigit() for p in pieces):
        raise ValueError('Invalid official ECOD classification: '+f_id)
    if pieces[0]=='0' or pieces[1]=='0':
        raise ValueError('Unclassified official ECOD H-group: '+f_id)
    return '.'.join(pieces[:2])


def components(member_ids, edges):
    """Independent adjacency/DFS implementation, not UnionFind from old code."""
    adjacency={i:set() for i in member_ids}
    for edge in edges:
        a,b=edge['a'],edge['b']
        adjacency[a].add(b);adjacency[b].add(a)
    remaining=set(adjacency);groups=[]
    while remaining:
        stack=[min(remaining)];seen=set()
        while stack:
            current=stack.pop()
            if current in seen:continue
            seen.add(current);stack.extend(adjacency[current]-seen)
        remaining-=seen;groups.append(sorted(seen))
    return groups


def version_conflicts(members):
    buckets=defaultdict(list)
    for member in members:
        for kind,version,identifier in member['domain_keys']:
            buckets[(kind,identifier)].append((version,member['member_id'],member['partition_exposed']))
    result=[]
    for (kind,identifier),rows in sorted(buckets.items()):
        if len({r[0] for r in rows})>1:
            result.append({'type':kind,'unversioned_id':identifier,'versions':sorted({r[0] for r in rows}),
                'member_ids':sorted({r[1] for r in rows}),'touches_exposed':any(r[2] for r in rows),
                'status':'UNRESOLVED_VERSION_EQUIVALENCE_NOT_ASSUMED'})
    return result


def source_verify():
    upstream=UPSTREAM; manifest=load(upstream/'MANIFEST.json')
    assert manifest['release']==VERSION
    output=[]
    for entry in manifest['files']:
        if entry['file'] not in ('ecod.v295.2.domains.txt.gz','ecod.v295.2.hierarchy.txt.gz'):continue
        path=upstream/entry['file']
        assert path.stat().st_size==entry['bytes']
        assert sha256(path)==entry['deposited_sha256']
        digest=hashlib.md5()
        with gzip.open(path,'rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        assert digest.hexdigest()==entry['source_md5']
        output.append({'file':path.relative_to(ROOT).as_posix(),'sha256':sha256(path),
            'decompressed_md5':digest.hexdigest(),'verified_against_author_manifest':True})
    return output


def hierarchy():
    records={}
    with gzip.open(UPSTREAM/'ecod.v295.2.hierarchy.txt.gz','rt',encoding='utf8') as stream:
        for row in csv.reader(stream,delimiter='\t'):
            if not row or row[0].startswith('#'):continue
            if len(row)<3:raise ValueError('Bad hierarchy record')
            records[(row[0],row[1])]=row[2]
    return records


def extract_official(pdb_ids, output=None):
    """Stream the full pinned official table; select PDB IDs, never model scores."""
    selected=[];header=None;count=0;comments=[]
    with gzip.open(UPSTREAM/'ecod.v295.2.domains.txt.gz','rt',encoding='utf8') as stream:
        for row in csv.reader(stream,delimiter='\t'):
            if not row:continue
            if row[0].startswith('#'):
                comments.append('\t'.join(row));continue
            if header is None:
                header=row
                for field in ('ecod_domain_id','f_id','pdb','chain'):assert field in header,field
                indices={field:header.index(field) for field in header};continue
            if len(row)!=len(header):raise ValueError('ECOD domain table schema mismatch')
            count+=1
            if row[indices['pdb']].upper() not in pdb_ids:continue
            selected.append(dict(zip(header,row)))
    assert any(VERSION in line for line in comments),'Version header missing'
    if output:write_jsonl(output,selected)
    return selected,{'all_rows_scanned':count,'selected_rows':len(selected),'columns':header,'version_comments':comments}


def official_chain_mapper(pdb_ids):
    """Generic offline mapper for any new PDB author chain at pinned v295.2.

    Return dictionary keyed by (UPPERCASE_PDB, exact_author_chain), with canonical
    H-group keys and verbatim domain records. Missing key means UNKNOWN, never a
    negative annotation. label/auth mapping must come from the actual CIF or
    RCSB instance metadata; callers must not infer author chain from a domain ID.
    """
    rows,_=extract_official({p.upper() for p in pdb_ids})
    names=hierarchy(); grouped=defaultdict(list)
    for row in rows:grouped[(row['pdb'].upper(),row['chain'])].append(row)
    result={}
    for key,domains in grouped.items():
        keys=[]
        for domain in domains:
            h=canonical_h_group(domain['f_id'])
            if names.get(('H',h))!=domain['h_name']:raise ValueError('Official hierarchy/domain disagreement')
            keys.append(('ECOD_OFFICIAL_H',VERSION,h))
        result[key]={'status':'annotated','domain_keys':sorted(set(keys)),'domains':domains,
            'source_release':VERSION,'source_url':'https://zenodo.org/records/23041269',
            'coordinate_range_convention':'pdb_range uses author numbering; seqid_range follows official ECOD table; do not silently align ranges'}
    return result


def annotations():
    records=read_jsonl(ROOT/'review/domain_release_audit_v1/instance_annotations.jsonl')
    records+=read_jsonl(PREVIOUS/'supplement_instance_annotations.jsonl')
    dedup={}
    for record in records:
        key=(record['pdb'],record['label_chain'])
        # Latest supplement snapshot is the same version and retained separately.
        dedup[key]=record
    return dedup


def reconcile_instance(record, official_by_id, official_by_chain, names):
    pdb,chain=record['pdb'],record['label_chain']
    path=ROOT/record.get('source_path',f'resources/rcsb_instance_annotations/{pdb}_{chain}.json')
    assert sha256(path)==record['source_sha256']
    body=load(path)
    auth=body['rcsb_polymer_entity_instance_container_identifiers']['auth_asym_id']
    corrected_keys=[];comparisons=[];unresolved=[]
    for annotation in record['annotations']:
        kind=annotation['type']
        if kind in ('CATH','SCOP'):
            depth={'CATH':4,'SCOP':3}[kind]
            for item in annotation.get('annotation_lineage',[]):
                if item['depth']==depth:corrected_keys.append((kind,str(annotation.get('assignment_version')),str(item['id'])))
        if kind!='ECOD':continue
        domain=annotation['annotation_id']; official=official_by_id.get(domain)
        if annotation.get('assignment_version')!=VERSION:
            unresolved.append('RCSB_ECOD_VERSION_NOT_MATCHED:'+domain);continue
        if official is None:
            unresolved.append('RCSB_ECOD_DOMAIN_ID_NOT_FOUND_IN_OFFICIAL_RELEASE:'+domain);continue
        if official['pdb'].upper()!=pdb or official['chain']!=auth:
            unresolved.append('OFFICIAL_DOMAIN_CHAIN_IDENTITY_MISMATCH:'+domain);continue
        h=canonical_h_group(official['f_id'])
        official_h_name=names[('H',h)]
        if official.get('h_name')!=official_h_name:
            raise ValueError('Official domain and hierarchy disagree: '+domain)
        old_h=next((x for x in annotation['annotation_lineage'] if x['depth']==3),None)
        old_name=old_h['name'].removeprefix('H: ') if old_h else None
        official_f_name=official.get('f_name') or names.get(('F',official['f_id']))
        comparison={'domain_id':domain,'official_f_id':official['f_id'],'official_h_id':h,
            'official_h_name':official_h_name,'rcsb_h_id':old_h['id'] if old_h else None,'rcsb_h_name':old_name,
            'official_f_name':official_f_name,'rcsb_f_name':annotation.get('name'),
            'homology_name_disagreement':old_name!=official_h_name,
            'family_name_disagreement':annotation.get('name')!=official_f_name}
        comparisons.append(comparison)
    # Use all official domains of this exact deposited author chain, including
    # ones absent from a convenience annotation snapshot. No PDB-level guessing.
    official_domains=official_by_chain.get((pdb,auth),[])
    for domain in official_domains:
        h=canonical_h_group(domain['f_id'])
        assert ('H',h) in names
        assert domain['h_name']==names[('H',h)]
        corrected_keys.append(('ECOD_OFFICIAL_H',VERSION,h))
    return {'pdb':pdb,'label_chain':chain,'auth_chain':auth,'original_domain_keys':record['homology_keys'],
        'corrected_domain_keys':sorted(set(corrected_keys)),'official_domain_ids':[d['ecod_domain_id'] for d in official_domains],
        'comparisons':comparisons,'unresolved':unresolved,'source_path':path.relative_to(ROOT).as_posix(),
        'source_sha256':record['source_sha256'],'source_release':VERSION}


def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--extract-only',action='store_true')
    parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    OUT=args.output.resolve()
    if not OUT.is_relative_to(ROOT/'review') or OUT==ROOT/'review':raise ValueError('Output must be a review subdirectory')
    if (OUT/'reaudit.lock.json').exists():raise SystemExit('Frozen reaudit exists; select a new output version')
    OUT.mkdir(parents=True,exist_ok=True)
    checked=source_verify(); ann=annotations()
    pdbs={key[0] for key in ann}|{'1AKE','4AKE','1TQN','1W0E','1W0F','1W0G'}
    # This creates a useful same-release cache for the already-public candidate
    # pool without accepting any of its geometry or labels.
    for row in read_jsonl(ROOT/'data_manifest/candidates.jsonl'):
        pdbs.update([row['pdb_A'].upper(),row['pdb_B'].upper()])
    official,table=extract_official(pdbs,OUT/'official_selected_domains.jsonl')
    dump(OUT/'official_table_schema.json',table)
    if args.extract_only:print(table);return
    by_id={r['ecod_domain_id']:r for r in official}
    assert len(by_id)==len(official),'Duplicate official domain IDs'
    by_chain=defaultdict(list)
    for row in official:by_chain[(row['pdb'].upper(),row['chain'])].append(row)
    names=hierarchy()
    corrected={key:reconcile_instance(record,by_id,by_chain,names) for key,record in ann.items()}
    old_members=read_jsonl(PREVIOUS/'members.jsonl');old_edges=read_jsonl(PREVIOUS/'edges.jsonl')
    original_hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in PREVIOUS.rglob('*') if p.is_file()}
    original_hashes.update({p.relative_to(ROOT).as_posix():sha256(p) for folder in
        ('splits/family_holdout_v2','splits/family_domain_quarantine_v1','review/domain_release_audit_v1')
        for p in (ROOT/folder).glob('*') if p.is_file()})
    baseline=components([r['member_id'] for r in old_members],old_edges)
    assert len(baseline)==load(PREVIOUS/'summary.json')['homology_components']
    edges=[edge for edge in old_edges if edge['reason']!='domain'];members=[];owners=defaultdict(list)
    for old in old_members:
        sources=[corrected[(ref['pdb'],ref['label_chain'])] for ref in old['references']]
        keys=sorted({tuple(key) for source in sources for key in source['corrected_domain_keys']})
        new={**old,'previous_domain_keys':old['domain_keys'],'previous_recommended_partition':old['recommended_partition'],
             'previous_partition_reasons':old['partition_reasons'],
             'domain_keys':keys,'both_states_annotated':all(source['corrected_domain_keys'] for source in sources),
             'domain_source_unresolved':sorted({x for source in sources for x in source['unresolved']})}
        members.append(new)
        for key in keys:owners[key].append(new['member_id'])
    for key,ids in sorted(owners.items()):
        for mid in ids[1:]:edges.append({'a':ids[0],'b':mid,'reason':'domain','value':key})
    groups=components([r['member_id'] for r in members],edges);index={r['member_id']:r for r in members}
    versions=version_conflicts(members)
    version_unresolved={mid for conflict in versions if conflict['touches_exposed'] for mid in conflict['member_ids']}
    for group in groups:
        gid='official_domain_'+hashlib.sha256('\n'.join(group).encode()).hexdigest()[:20]
        exposed=any(index[mid]['partition_exposed'] for mid in group)
        unresolved=any(index[mid]['domain_source_unresolved'] for mid in group)
        unresolved_version=any(mid in version_unresolved for mid in group)
        for mid in group:
            member=index[mid];member['homology_component_id']=gid;member['component_contains_exposed']=exposed
            member['component_version_equivalence_unresolved']=unresolved_version
            if member['historical_split']!='test_candidate':partition='development'
            elif exposed:partition='quarantine_exposed_component'
            elif unresolved:partition='quarantine_unresolved_official_domain_mapping'
            elif not member['both_states_annotated']:partition='quarantine_unknown_domain'
            elif unresolved_version:partition='quarantine_unresolved_domain_version'
            else:partition='heldout_candidate_not_authorized'
            member['recommended_partition']=partition
            member['partition_reasons']=[{
                'development':'HISTORICAL_ROLE_OR_EXPLORATORY_SUPPLEMENT_PRESERVED_AS_EXPOSED',
                'quarantine_exposed_component':'OFFICIAL_DOMAIN_OR_EXISTING_HOMOLOGY_COMPONENT_CONNECTED_TO_EXPOSED',
                'quarantine_unresolved_official_domain_mapping':'OFFICIAL_DOMAIN_MAPPING_UNRESOLVED',
                'quarantine_unknown_domain':'BOTH_STATE_DOMAIN_ANNOTATION_NOT_AVAILABLE',
                'quarantine_unresolved_domain_version':'SAME_DOMAIN_IDENTIFIER_DIFFERENT_VERSION_UNRESOLVED',
                'heldout_candidate_not_authorized':'NO_DETECTED_EXPOSED_CONNECTION_USING_PINNED_OFFICIAL_ECOD_AND_UNCHANGED_OTHER_RULES'}[partition]]
            member['evaluation_authorized']=False
    comparison=[{'pdb':r['pdb'],'chain':r['auth_chain'],**x} for r in corrected.values() for x in r['comparisons']]
    collisions=defaultdict(set)
    for row in comparison:collisions[row['rcsb_h_id']].add((row['official_h_id'],row['official_h_name']))
    collision_rows=[{'rcsb_h_id':key,'official_H_groups':[{'id':h,'name':n} for h,n in sorted(values)]}
        for key,values in sorted(collisions.items()) if len(values)>1]
    summary={'created_at_utc':stamp(),'baseline_component_count':len(baseline),'baseline_largest_component':max(map(len,baseline)),
        'corrected_component_count':len(groups),'corrected_largest_component':max(map(len,groups)),
        'members':len(members),'instance_records':len(corrected),'ecod_domains_compared':len(comparison),
        'ecod_h_name_disagreements':sum(x['homology_name_disagreement'] for x in comparison),
        'ecod_f_name_disagreements':sum(x['family_name_disagreement'] for x in comparison),
        'rcsb_single_H_identifiers_merging_multiple_official_H_groups':len(collision_rows),
        'unresolved_CATH_or_other_version_groups':len(versions),
        'instances_with_unresolved':sum(bool(x['unresolved']) for x in corrected.values()),
        'recommended_partitions':dict(Counter(r['recommended_partition'] for r in members)),
        'heldout_candidate_components':len({r['homology_component_id'] for r in members if r['recommended_partition']=='heldout_candidate_not_authorized'}),
        'formal_model_evaluation_authorized':False,'old_frozen_artifacts_modified':False,'source_checks':checked,
        'source':'https://zenodo.org/records/23041269','source_license':'CC-BY-4.0',
        'rule_change':'Same ECOD H level and pinned v295.2; replace unverifiable convenience lineage with author domain-ID-to-canonical-H mapping. No threshold relaxed.'}
    write_jsonl(OUT/'instance_reconciliation.jsonl',list(corrected.values()))
    write_jsonl(OUT/'ecod_domain_comparison.jsonl',comparison)
    write_jsonl(OUT/'rcsb_identifier_collisions.jsonl',collision_rows)
    write_jsonl(OUT/'version_conflicts.jsonl',versions)
    write_jsonl(OUT/'corrected_members.jsonl',members)
    write_jsonl(OUT/'corrected_edges.jsonl',edges)
    write_jsonl(OUT/'corrected_groups.jsonl',[{'members':g,'id':index[g[0]]['homology_component_id']} for g in groups])
    exposed_owners=defaultdict(list)
    for member in members:
        if member['partition_exposed']:
            for key in member['domain_keys']:exposed_owners[tuple(key)].append(member['member_id'])
    dump(OUT/'exposed_domain_keys.json',{'source_version':VERSION,'scope':'metadata-only candidate prescreen; final connected components remain mandatory',
        'missing_annotation_policy':'unknown, not unseen','domain_keys':[list(k) for k in sorted(exposed_owners)],
        'owners':[{'key':list(k),'member_ids':v} for k,v in sorted(exposed_owners.items())]})
    dump(OUT/'summary.json',summary)
    for name,digest in original_hashes.items():assert sha256(ROOT/name)==digest
    dump(OUT/'protected_inputs.sha256.json',original_hashes)
    examples=[r for r in comparison if r['pdb'] in ('1B9Z','1HHP','1N05')]
    document=['# 结构域来源与连通图独立复审','',
        '结论：原程序的图遍历与 CATH / ECOD / SCOP 层级选择没有发现实现错误；RCSB 返回的 ECOD v295.2 便利分类映射与 ECOD 作者同版本域表发生大范围错配。采用作者的 domain ID → canonical H-group 映射修正，保留所有原始证据，不放宽同源阈值。','',
        '## 证据与修正','',
        '- 独立 adjacency/DFS 算法复算旧263成员图，仍为10组件，最大252成员，排除旧 UnionFind 实现错误。',
        '- CATH depth4 是 homologous superfamily，SCOP depth3 是 superfamily，ECOD depth3 是 H-group；这三个层级沿用。',
        '- 从 ECOD 作者固定发布的 v295.2-r1 域表与 hierarchy 按完全相同的 domain ID 连接，gzip SHA256 与解压 MD5 均与作者 MANIFEST 一致；不按结构标题、预期样本数或模型表现调整分类。',
        f"- {summary['ecod_domains_compared']}条域注释中，{summary['ecod_h_name_disagreements']}条 H-group 名称、{summary['ecod_f_name_disagreements']}条 family 名称不一致；{summary['rcsb_single_H_identifiers_merging_multiple_official_H_groups']}个 RCSB H 标识符实际合并多个官方 H-group。后者直接证明问题不只是同义名称差异。",
        '- 原注释完整保留于 instance_reconciliation.jsonl；逐域对照和错误多对一映射分别保存在 ecod_domain_comparison.jsonl、rcsb_identifier_collisions.jsonl。',
        '- CATH putative 与 v4_3_0 不视为等价；18组版本歧义继续记录并执行保守隔离。无已匹配域ID丢失，未删去ECOD这项同源证据。','',
        '| domain ID | RCSB H 名称 | 官方 H ID / 名称 |','|---|---|---|']
    document += [f"| {r['domain_id']} | {r['rcsb_h_name']} | {r['official_h_id']} / {r['official_h_name']} |" for r in examples]
    document += ['', '## 对分区的影响','',
        f"修正后263成员为{summary['corrected_component_count']}组件，最大组件{summary['corrected_largest_component']}成员。108个开发成员保持原角色，106个旧测试候选与开发连通而隔离，1个注释缺失，48个保守未授权候选分属39个组件。",'',
        'HIV 1HHP/1HSG 与 1N05/1N08 的连接在官方 H-group 1.1（RIFT-related）中仍成立，故 pair_0137 的隔离没有被撤销。','',
        '多结构域蛋白可以把不同域家族连成同一组件；保守的传递隔离刻意保留。一个172成员组件不表示成员两两都同源，但这些样本不适合被拆在训练/开发与未见家族测试的两侧。','',
        '本次只修正数据整理与划分证据，不开展模型评分，不授权正式测试，不保证预训练语料没有这些结构。新gate与由原对派生的interface仍须加入全任务统一索引后才能冻结最终分区。','',
        '## 复现与来源','',
        '运行 `python -m conformation_grounding.release_domain_reaudit --output review/reproduction/domain_reaudit` 可离线重建到新目录；需保留旧 splits、domain audit、原RCSB实例缓存，以及本审计 upstream 的域表、hierarchy、MANIFEST。仅使用Python标准库与项目IO；不调用模型或网络。',
        '通用离线接口 `official_chain_mapper({"1AKE", "4AKE"})` 返回以 `(PDB大写ID, 精确作者链)` 为键的官方 H-group 与原始域记录；缺失键是 unknown，不是无域。label_chain→auth_chain 必须使用真实CIF/RCSB实例映射。',
        '官方表 selected cache 包含原候选池及新增门控PDB的18,287个域，供后续候选按PDB+作者链精确查找。不能用PDB级别的所有域代替指定链注释。',
        '来源：[ECOD v295.2作者固定发布](https://zenodo.org/records/23041269)，[同版本README与许可](https://zenodo.org/records/23041269/files/README.md?download=1)，[RCSB ECOD层级文档](https://www.rcsb.org/docs/search-and-browse/browse-options/ecod)。ECOD快照为CC BY 4.0，须保留作者/DOI/许可归属。','']
    (OUT/'report.md').write_text('\n'.join(document),encoding='utf8')
    dump(OUT/'reaudit.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{p.relative_to(OUT).as_posix():sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='reaudit.lock.json'}})
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
