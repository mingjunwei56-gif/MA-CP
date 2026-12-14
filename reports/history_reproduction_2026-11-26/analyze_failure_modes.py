"""Paired GT-level diagnostic on saved predictions; no model changes or GT-based correction."""
import csv,json,hashlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon
from analyze_saved import ROOT,PLATFORM,HERE


def matches(pred,scores,gt):
    pp=np.array([Polygon(x[:4,:2]) for x in pred],dtype=object)
    gg=np.array([Polygon(x[:4,:2]) for x in gt],dtype=object)
    if len(pp) and len(gg):
        iou=(shapely.area(shapely.intersection(pp[:,None],gg[None,:]))/
             shapely.area(shapely.union(pp[:,None],gg[None,:]))).astype(np.float32)
    else:iou=np.empty((len(pp),len(gg)),dtype=np.float32)
    result={}
    for t in (.3,.5,.7):
        available=list(range(len(gt)));pairs={}
        for p in np.argsort(-scores):
            values=iou[p,available]
            if len(values) and np.max(values)>=t:
                g=available.pop(int(np.argmax(values)));pairs[g]=int(p)
        result[t]=pairs
    return result,iou


def summary(values):
    a=np.asarray(values,dtype=float)
    return None if not len(a) else dict(count=len(a),median=float(np.median(a)),p90=float(np.quantile(a,.9)),max=float(a.max()))


def main():
    out=HERE/'failure_modes';out.mkdir(exist_ok=False)
    metrics={mode:list(csv.DictReader((PLATFORM/'runs'/run/'frame_metrics.csv').open()))
             for mode,run in [('sync','028_sync_diagnostics'),('delay','029_delay1_diagnostics')]}
    scenes=json.loads((PLATFORM/'opv2v_test_manifest.json').read_text())['scene_details']
    totals=Counter();by_scene=defaultdict(Counter);details=[];distances=defaultdict(list)
    for i in range(2170):
        paths=[PLATFORM/'runs'/run/'predictions'/f'{i:06d}.npz' for run in ('028_sync_diagnostics','029_delay1_diagnostics')]
        with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
            assert np.array_equal(a['gt_boxes'],b['gt_boxes']),(i,'GT differ')
            gt=a['gt_boxes'];ms,si=matches(a['pred_boxes'],a['pred_scores'],gt);md,di=matches(b['pred_boxes'],b['pred_scores'],gt)
            for mode,m in [('sync',ms),('delay',md)]:
                for t in m:assert len(m[t])==int(metrics[mode][i][f'tp_{int(t*100)}'])
            scene=int(metrics['sync'][i]['scenario_index'])
            lost=set(ms[.7])-set(md[.7]);gained=set(md[.7])-set(ms[.7])
            counts=Counter(gt=len(gt),sync_tp70=len(ms[.7]),delay_tp70=len(md[.7]),
                           lost_sync_tp70=len(lost),gained_delay_tp70=len(gained))
            for g in lost:
                category='matched50_not70' if g in md[.5] else ('matched30_not50' if g in md[.3] else 'unmatched_at30')
                counts[category]+=1
                p=int(np.argmax(di[:,g])) if len(di) else None
                best=float(di[p,g]) if p is not None else 0.
                residual=float(np.linalg.norm(b['pred_boxes'][p,:,:2].mean(axis=0)-gt[g,:,:2].mean(axis=0))) if p is not None else None
                if residual is not None and best>=.3:distances[category].append(residual)
                details.append(dict(frame=i,scene=scene,scene_id=scenes[scene]['scene_id'],gt_index_in_frame=g,
                                    category=category,delay_best_iou=best,best_box_center_residual_m=residual,
                                    note='Best IoU diagnostic can reuse one prediction across GT; category uses original one-to-one matching.'))
            counts['lost_with_any_box_iou_ge70']=sum(bool(len(di) and np.max(di[:,g])>=.7) for g in lost)
            counts['lost_with_no_box_iou_ge70']=len(lost)-counts['lost_with_any_box_iou_ge70']
            totals.update(counts);by_scene[scene].update(counts)
        if (i+1)%500==0:print('GT diagnostic',i+1,flush=True)
    assert totals['sync_tp70']-totals['delay_tp70']==totals['lost_sync_tp70']-totals['gained_delay_tp70']
    scene_rows=[dict(scene=k,scene_id=scenes[k]['scene_id'],**dict(v)) for k,v in sorted(by_scene.items())]
    source_files=[PLATFORM/'runs'/run/'result.json' for run in ('024_intermediate_sync_full','025_intermediate_delay1_full','028_sync_diagnostics','029_delay1_diagnostics','cv04_delay1_full')]
    source_results={p.parent.name:json.loads(p.read_text()) for p in source_files}
    with (out/'lost_gt_diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    result=dict(status='HISTORY_GT_FAILURE_MODES_ANALYZED',frames=2170,totals=dict(totals),
        fractions_of_lost_sync_tp70={k:totals[k]/totals['lost_sync_tp70'] for k in ('matched50_not70','matched30_not50','unmatched_at30','lost_with_any_box_iou_ge70','lost_with_no_box_iou_ge70')},
        residual_statistics={k:summary(v) for k,v in distances.items()},per_scene=scene_rows,
        historical_ap70={k:v['ap70'] for k,v in source_results.items()},
        sources_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        limitations=['GT-index matches relate predictions in the same frame only; no cross-frame object identity inferred.',
            'Counts are not an additive AP decomposition; AP depends on false positives, score ordering and recall.',
            'Unmatched at IoU0.3 does not prove physically absent detection: low confidence/NMS/large error can all cause it.',
            'Best-box center error is residual localization error, not ground-truth target movement or pose error.',
            'Historical ablations are supporting evidence, not a newly hash-verified paired inference suite.'])
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','totals','fractions_of_lost_sync_tp70','residual_statistics')},indent=2))


if __name__=='__main__':main()
