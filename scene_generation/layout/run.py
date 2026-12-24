from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import hashlib
import json
import math
import time
import traceback
import engine as E

HERE=Path(__file__).resolve().parent


def inputs():
    sources=json.loads((E.PROJECT/'layout_rebuild_20260906/inputs/source_rows.json').read_bytes())
    metadata={r['scene_key']:r for r in map(json.loads,(E.PROJECT/'layout_rebuild_20260906/build_shell_openings_only_v22/scene_manifest_v22.local.jsonl').open())}
    return [dict(r,floor_area_m2=metadata[r['scene_key']]['floor_area_m2']) for r in sources]


def quotas(rows,workers):
    cat=json.loads(E.CATALOG.read_bytes());total=sum(E.density(r['floor_area_m2']) for r in rows if r['split']=='train')
    pools=cat['by_fine'];nmax=max(map(len,pools.values()))
    weights={u:min(3,math.sqrt(nmax/len(us))) for us in pools.values() for u in us}
    norm=sum(weights.values());target={u:math.floor(total*w/norm) for u,w in weights.items()}
    residual=total-sum(target.values())
    for u in sorted(weights,key=lambda u:(-((total*weights[u]/norm)%1),u))[:residual]:target[u]+=1
    budgets=[{} for _ in range(workers)]
    capacity=[sum(E.density(r['floor_area_m2']) for r in rows if r['split']=='train' and E.b.stable_int(25,'scene_shard',r['scene_key'])%workers==s) for s in range(workers)]
    for u,q in target.items():
        exact=[q*c/total for c in capacity]
        values=[math.floor(x) for x in exact]
        for s in sorted(range(workers),key=lambda s:(-(exact[s]%1),E.b.stable_int(25,u,s)))[:q-sum(values)]:values[s]+=1
        for s in range(workers):budgets[s][u]=values[s]
    delta=[capacity[s]-sum(budgets[s].values()) for s in range(workers)]
    for dst in range(workers):
        while delta[dst]>0:
            src=next(s for s in range(workers) if delta[s]<0)
            for u in sorted(target,key=lambda u:(budgets[dst][u]-budgets[src][u],u)):
                if not budgets[src][u]:continue
                budgets[src][u]-=1;budgets[dst][u]+=1;delta[src]+=1;delta[dst]-=1
                if delta[dst]==0 or delta[src]==0:break
    assert all(sum(budgets[s].values())==capacity[s] for s in range(workers))
    assert all(sum(b[u] for b in budgets)==q for u,q in target.items())
    return target,budgets,total


def shard(payload):
    E.initialize();out=Path(payload['out']);p=E.Planner(payload['quotas'],20260907+payload['index']*100003)
    summary=Counter();start=time.time();results=[]
    for n,row in enumerate(payload['rows'],1):
        path=out/'layouts'/row['scene_key']/'layout_3d_v25.json';record=out/'records'/f"{row['scene_key']}.json"
        before_counts=p.counts.copy();before_fine=p.fine_counts.copy()
        try:
            if path.exists():
                raw=path.read_bytes();doc=E.e.orjson.loads(raw)
                assert doc['rebuild_v25']['build_signature']==E.SIGNATURE
                assert doc['rebuild_v25']['source_sha256']==hashlib.sha256(Path(row['source_v2']).read_bytes()).hexdigest()
                assert not E.e.audit_document(doc)
                fixed=E.m.fixed(doc)
                result=dict(uid=Counter(r['asset']['asset_id'] for r in fixed.values()),fine=Counter(r['fine_class'] for r in fixed.values()),
                    count=len(fixed),target=E.density(row['floor_area_m2']),area=row['floor_area_m2'],qa_pass=True,density_pass=len(fixed)>=60,
                    scene_key=row['scene_key'],base_scene=row['base_scene'],split=row['split'],output=str(path),sha256=hashlib.sha256(raw).hexdigest())
                if record.exists():
                    previous=json.loads(record.read_bytes());assert previous['sha256']==result['sha256'] and previous['uid']==result['uid']
                else:E.e.atomic_json(record,result)
                assert all(p.counts[u]+n<=p.quotas[u] for u,n in result['uid'].items()) or row['split']!='train'
                if row['split']=='train':p.counts.update(result['uid']);p.fine_counts.update(result['fine'])
            else:
                t=time.time();doc,result=p.build(row)
                raw=E.e.orjson.dumps(doc,option=E.e.orjson.OPT_APPEND_NEWLINE)
                assert not E.e.audit_document(E.e.orjson.loads(raw))
                E.e.exact_publish(raw,path)
                result.update(scene_key=row['scene_key'],base_scene=row['base_scene'],split=row['split'],
                    output=str(path),sha256=hashlib.sha256(raw).hexdigest(),elapsed_seconds=time.time()-t)
                E.e.atomic_json(record,result)
            results.append(result);summary['success']+=1
            if not result['density_pass']:summary['below_60']+=1
        except Exception as ex:
            p.counts=before_counts;p.fine_counts=before_fine;summary['failed']+=1
            error=dict(scene=row['scene_key'],error=str(ex),traceback=traceback.format_exc())
            E.e.atomic_json(out/'failures'/f"{row['scene_key']}.json",error)
            print(json.dumps(error),flush=True)
        progress=dict(shard=payload['index'],processed=n,expected=len(payload['rows']),**summary,elapsed_seconds=time.time()-start)
        E.e.atomic_json(out/'progress'/f"{payload['index']}.json",progress)
        if n%10==0 or payload['pilot']:print(json.dumps(progress),flush=True)
    E.e.atomic_json(out/'shards'/f"{payload['index']}.json",dict(results=results,uid_counts=p.counts,summary=summary))
    return dict(index=payload['index'],**summary)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=16);ap.add_argument('--scenes',nargs='*');ap.add_argument('--edge-pilot',action='store_true');ap.add_argument('--out-name');args=ap.parse_args()
    rows=inputs();target,budgets,total=quotas(rows,args.workers)
    if args.pilot:
        wanted=set(args.scenes or ['97722','71588','0','11072','12883','11646','34439','80603'])
        if args.edge_pilot:
            byarea=sorted(rows,key=lambda r:r['floor_area_m2'])
            wanted.update(r['scene_key'] for r in byarea[:24]+byarea[-16:])
        rows=[r for r in rows if r['scene_key'] in wanted];assert len(rows)==len(wanted)
    else:
        pilot=json.loads((HERE/'pilot/summary.json').read_bytes())
        assert pilot['success']>=8 and pilot.get('below_60',0)==0,'Full run requires a passing density pilot'
        raise RuntimeError('Full run gated pending hanging-asset decision and independent pilot review')
    out=HERE/(args.out_name or ('edge_pilot' if args.edge_pilot else ('pilot' if args.pilot else 'build')));out.mkdir(parents=True,exist_ok=True)
    E.e.atomic_json(out/'parameters.json',dict(workers=args.workers,total_train_budget=total,uid_min=min(target.values()),uid_max=max(target.values()),layout_release_activated=False))
    shards=[[] for _ in range(args.workers)]
    for row in rows:shards[E.b.stable_int(25,'scene_shard',row['scene_key'])%args.workers].append(row)
    summary=Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(shard,dict(rows=rs,index=i,quotas=budgets[i],out=str(out),pilot=args.pilot)) for i,rs in enumerate(shards) if rs]
        for f in as_completed(fs):
            result=f.result();summary.update({k:v for k,v in result.items() if k!='index'})
    E.e.atomic_json(out/'summary.json',dict(summary));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
