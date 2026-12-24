from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import time
import traceback
import engine as E
import run


def frozen_json(path, value):
    E.e.exact_publish((json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode(),path)


def build(rows, budgets, root, workers, pilot=False):
    shards=[[] for _ in range(workers)]
    for r in rows:shards[E.b.stable_int(25,'scene_shard',r['scene_key'])%workers].append(r)
    summary=Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run.shard,dict(rows=rs,index=i,quotas=budgets[i],out=str(root),pilot=pilot))
            for i,rs in enumerate(shards) if rs]
        for f in as_completed(futures):
            summary.update({k:v for k,v in f.result().items() if k!='index'})
    E.e.atomic_json(root/'summary.json',dict(summary))
    return summary


def readback(payload):
    if not E.ASSETS:E.initialize()
    row,root=payload;root=Path(root)
    try:
        rec=json.loads((root/'records'/f"{row['scene_key']}.json").read_bytes())
        raw=Path(rec['output']).read_bytes();doc=E.e.orjson.loads(raw)
        assert rec['sha256']==hashlib.sha256(raw).hexdigest()
        assert (str(doc['scene']),doc['base_scene'],doc['split'])==(row['scene_key'],row['base_scene'],row['split'])
        assert doc['rebuild_v25']['build_signature']==E.SIGNATURE
        assert doc['asset_catalog']['sha256']==E.CAT_SHA
        assert doc['rebuild_v25']['source_sha256']==hashlib.sha256(Path(row['source_v2']).read_bytes()).hexdigest()
        errors=E.e.audit_document(doc);assert not errors,str(errors[:8])
        fixed=E.m.fixed(doc);rooms=E.b.room_polygons(doc['structure'])
        for iid,item in fixed.items():
            rest=dict(doc,instances={k:v for k,v in doc['instances'].items() if k!=iid})
            assert E.valid(rest,item,rooms,record_id=iid),iid
        uid=Counter(v['asset']['asset_id'] for v in fixed.values())
        fine=Counter(v['fine_class'] for v in fixed.values())
        assert set(uid)<=set(E.ASSETS) and dict(uid)==rec['uid'] and dict(fine)==rec['fine']
        return dict(scene_key=row['scene_key'],base_scene=row['base_scene'],split=row['split'],
            output=rec['output'],sha256=rec['sha256'],count=len(fixed),target=E.density(row['floor_area_m2']),
            wall_instances=sum(v['placement_role']=='wall_mounted' for v in fixed.values()),uid=uid,fine=fine)
    except Exception:
        return dict(scene_key=row['scene_key'],error=traceback.format_exc())


def audit(rows,root,workers,target,pilot=False):
    uid=Counter();fine=Counter();summary=Counter();failures=[];manifest=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(readback,((r,str(root)) for r in rows),chunksize=8):
            if 'error' in result:failures.append(result);continue
            summary['audited']+=1;summary[result['split']+'_scenes']+=1
            summary['below_60']+=result['count']<60
            summary['below_area_target']+=result['count']<result['target']
            summary['without_wall_instances']+=result['wall_instances']==0
            if result['split']=='train':uid.update(result['uid']);fine.update(result['fine'])
            manifest.append({k:v for k,v in result.items() if k not in {'uid','fine'}})
    counts=[uid[u] for u in E.ASSETS];minimum=min(counts);maximum=max(counts)
    report=dict(summary,expected=len(rows),errors=len(failures),uid_min=minimum,uid_max=maximum,
        uid_max_min_ratio=maximum/minimum if minimum else None,zero_occurrence_uids=sum(x==0 for x in counts),
        pilot=pilot,build_signature=E.SIGNATURE,catalog_sha256=E.CAT_SHA,layout_release_activated=False,
        train_uid_counts=uid,train_fine_counts=fine)
    report['geometry_density_pass']=summary['audited']==len(rows) and not failures and not summary['below_area_target']
    report['uid_balance_pass']=minimum>0 and maximum<=5*minimum
    report['acceptance_pass']=report['geometry_density_pass'] and (pilot or report['uid_balance_pass'])
    E.e.atomic_json(root/'actual_audit.json',report)
    E.e.atomic_json(root/'audit_failures.json',failures)
    data=io.StringIO();writer=csv.writer(data);writer.writerow(['asset_uid','fine_category','train_occurrence','target_occurrence'])
    for u in sorted(E.ASSETS):writer.writerow([u,E.ASSETS[u]['fine_category'],uid[u],target[u]])
    E.e.exact_publish(data.getvalue().encode(),root/'uid_train_occurrence.csv')
    E.e.exact_publish(b''.join(E.e.orjson.dumps(r)+b'\n' for r in manifest),root/'candidate_scene_manifest.jsonl')
    return report


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=24)
    args=ap.parse_args();assert 1<=args.workers<=64
    root=Path(args.out).resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'BUILD.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    E.initialize();started=time.time()
    def status(phase,**kw):
        value=dict(phase=phase,pid=os.getpid(),workers=args.workers,started_at=started,updated_at=time.time(),
            output=str(root),catalog=str(E.CATALOG),build_signature=E.SIGNATURE,rendering_started=False)
        value.update(kw)
        E.e.atomic_json(root/'STATUS.json',value);print(json.dumps(value),flush=True)
    try:
        rows=run.inputs();assert len(rows)==100414 and len({r['scene_key'] for r in rows})==len(rows)
        splits={}
        for r in rows:
            assert splits.setdefault(r['base_scene'],r['split'])==r['split'],'base-scene split leakage'
        target,budgets,total=run.quotas(rows,args.workers)
        parameters=dict(workers=args.workers,build_signature=E.SIGNATURE,catalog_sha256=E.CAT_SHA,
            total_scenes=len(rows),splits=dict(Counter(r['split'] for r in rows)),total_train_budget=total,
            target_uid_min=min(target.values()),target_uid_max=max(target.values()),
            source_rows_sha256=hashlib.sha256(E.e.orjson.dumps(rows,option=E.e.orjson.OPT_SORT_KEYS)).hexdigest())
        frozen_json(root/'parameters.json',parameters);frozen_json(root/'inputs/source_rows.json',rows)
        frozen_json(root/'inputs/uid_targets.json',target);frozen_json(root/'inputs/shard_budgets.json',budgets)
        E.e.exact_publish(E.CATALOG.read_bytes(),root/'inputs/asset_catalog_v26.json')
        for filename in ['engine.py','run.py','batch.py','test_engine.py']:
            E.e.exact_publish((E.HERE/filename).read_bytes(),root/'_code'/filename)
        status('preflight',**parameters)
        byarea=sorted(rows,key=lambda r:r['floor_area_m2'])
        wanted={'97722','71588','0','11072','12883','11646','34439','80603'}
        wanted.update(r['scene_key'] for r in byarea[:24]+byarea[-16:])
        pilot=[r for r in rows if r['scene_key'] in wanted]
        pilotroot=root/'_validation/preflight48'
        build(pilot,budgets,pilotroot,args.workers,True)
        check=audit(pilot,pilotroot,args.workers,target,True)
        if not check['acceptance_pass']:
            status('preflight_failed',audit=str(pilotroot/'actual_audit.json'));return 2
        status('full_build_running',total_scenes=len(rows),preflight_passed=len(pilot))
        build(rows,budgets,root,args.workers)
        status('full_readback_running',total_scenes=len(rows))
        check=audit(rows,root,args.workers,target)
        status('candidate_verified' if check['acceptance_pass'] else 'needs_repair',
            audit=str(root/'actual_audit.json'),uid_min=check['uid_min'],uid_max=check['uid_max'],
            errors=check['errors'],below_area_target=check.get('below_area_target',0),layout_release_activated=False)
        return 0 if check['acceptance_pass'] else 3
    except Exception:
        status('failed',error=traceback.format_exc());raise


if __name__=='__main__':raise SystemExit(main())
