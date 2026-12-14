"""Recompute AP from archived predictions, validate per-frame matching, no inference edits."""
import ast, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PLATFORM=ROOT/'cosdh_platform'


def exact_ap_functions():
    p=ROOT/'CoSDH-main/opencood/utils/eval_utils.py'
    tree=ast.parse(p.read_text(encoding='utf8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('voc_ap','calculate_ap')]
    namespace={'np':np}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),namespace)
    return namespace['calculate_ap']


def frame_stats(pred, scores, gt):
    # Original evaluator uses XY polygons from first four corners, not 3D IoU.
    # Cache float32 pairwise IoUs, preserving original greedy score/match order.
    pp=np.array([Polygon(x[:4,:2]) for x in pred],dtype=object)
    gg=np.array([Polygon(x[:4,:2]) for x in gt],dtype=object)
    if len(pp) and len(gg):
        inter=shapely.area(shapely.intersection(pp[:,None],gg[None,:]))
        union=shapely.area(shapely.union(pp[:,None],gg[None,:]))
        if np.any(union==0):raise ValueError('Zero-area union')
        iou=(inter/union).astype(np.float32)
    else:iou=np.empty((len(pp),len(gg)),dtype=np.float32)
    order=np.argsort(-scores)
    result={}
    for threshold in (.3,.5,.7):
        available=list(range(len(gg)));tp=[];fp=[]
        for i in order:
            vals=iou[i,available]
            if len(vals)==0 or np.max(vals)<threshold:tp.append(0);fp.append(1)
            else:
                tp.append(1);fp.append(0);available.pop(int(np.argmax(vals)))
        result[threshold]=dict(tp=tp,fp=fp,score=scores[order].tolist(),gt=len(gg))
    return result


def aggregate(records,indices):
    stat={t:dict(tp=[],fp=[],score=[],gt=0) for t in (.3,.5,.7)}
    for i in indices:
        for t in stat:
            for key in ('tp','fp','score'):stat[t][key]+=records[i][t][key]
            stat[t]['gt']+=records[i][t]['gt']
    calc=exact_ap_functions()
    return {f'ap{int(t*100)}':calc(stat,t)[0] for t in stat}


def main():
    out=HERE/'saved_audit'
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    manifest=json.loads((PLATFORM/'opv2v_test_manifest.json').read_text())
    datasets={};npz_manifest=[];frame_rows={};audits={}
    for label,run in [('sync','028_sync_diagnostics'),('delay1','029_delay1_diagnostics')]:
        path=PLATFORM/'runs'/run
        rows=list(csv.DictReader((path/'frame_metrics.csv').open()))
        audit=[json.loads(x) for x in (path/'history_audit.jsonl').read_text().splitlines()]
        records=[];gt_digest=hashlib.sha256();prefix=hashlib.sha256()
        for i,row in enumerate(rows):
            p=path/'predictions'/f'{i:06d}.npz'
            with np.load(p,allow_pickle=False) as z:
                pred=z['pred_boxes'];scores=z['pred_scores'];gt=z['gt_boxes']
                s=frame_stats(pred,scores,gt)
                for t in s:
                    assert sum(s[t]['tp'])==int(row[f'tp_{int(t*100)}']),(label,i,t,'tp')
                    assert sum(s[t]['fp'])==int(row[f'fp_{int(t*100)}']), (label,i,t,'fp')
                payload=str((i,gt.shape)).encode()+np.ascontiguousarray(gt).tobytes()
                gt_digest.update(payload)
                if i<10:prefix.update(payload)
            records.append(s)
            npz_manifest.append(dict(mode=label,frame=i,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            if (i+1)%500==0:print('Recomputed',label,i+1,flush=True)
        result=json.loads((path/'result.json').read_text())
        aps=aggregate(records,range(len(rows)))
        assert gt_digest.hexdigest()==result['gt_sha256']
        assert all(abs(aps[k]-result[k])<1e-7 for k in aps),(aps,result)
        datasets[label]=dict(records=records,result=result,full=aps,first10=aggregate(records,range(10)),
                             first10_gt_sha256=prefix.hexdigest())
        frame_rows[label]=rows;audits[label]=audit
    assert len(frame_rows['sync'])==len(frame_rows['delay1'])==2170
    for a,b in zip(frame_rows['sync'],frame_rows['delay1']):
        assert all(a[k]==b[k] for k in ('frame','scenario_index','timestamp_key','gt_count'))
    early=PLATFORM/'runs/020_history_delay1_smoke'
    early_result=json.loads((early/'result.json').read_text())
    early_audit=[json.loads(x) for x in (early/'history_audit.jsonl').read_text().splitlines()]
    full_early_audit=[json.loads(x) for x in (PLATFORM/'runs/021_history_delay1_full/history_audit.jsonl').read_text().splitlines()]
    assert early_audit==audits['delay1'][:10]==full_early_audit[:10]
    assert datasets['delay1']['first10_gt_sha256']==early_result['gt_sha256']
    scene_rows=[]
    for scene in range(16):
        indices=[i for i,r in enumerate(frame_rows['sync']) if int(r['scenario_index'])==scene]
        a=aggregate(datasets['sync']['records'],indices);b=aggregate(datasets['delay1']['records'],indices)
        st=sum(int(frame_rows['sync'][i]['tp_70']) for i in indices)
        dt=sum(int(frame_rows['delay1'][i]['tp_70']) for i in indices)
        g=sum(int(frame_rows['sync'][i]['gt_count']) for i in indices)
        scene_rows.append(dict(scene=scene,scene_id=manifest['scene_details'][scene]['scene_id'],
            frames=len(indices),gt=g,sync_ap70=a['ap70'],delay1_ap70=b['ap70'],
            ap70_drop_pp=100*(a['ap70']-b['ap70']),sync_tp70=st,delay1_tp70=dt,tp70_drop=st-dt,
            warmup=sum(audits['delay1'][i]['warmup_ego_only'] for i in indices)))
    row=scene_rows[0]
    slices={}
    for name,indices in [('first10',list(range(10))),('scene0_rest',list(range(10,row['frames']))),
                         ('all_other_scenes',list(range(row['frames'],2170))),
                         ('nonwarmup',[i for i in range(2170) if not audits['delay1'][i]['warmup_ego_only']])]:
        slices[name]={label:aggregate(x['records'],indices) for label,x in datasets.items()}
    prefix_equal=all(abs(datasets['delay1']['first10'][k]-early_result[k])<1e-7 for k in ('ap30','ap50','ap70'))
    summary=dict(status='SAVED_PREDICTIONS_RECOMPUTED',frames=2170,
        full={k:v['full'] for k,v in datasets.items()},slices=slices,ap_numeric_tolerance=1e-7,
        full_max_ap_numeric_diff={k:max(abs(v['full'][a]-v['result'][a]) for a in v['full']) for k,v in datasets.items()},
        historical_smoke_prefix_ap_match=prefix_equal,
        historical_smoke_prefix_max_ap_diff=max(abs(datasets['delay1']['first10'][k]-early_result[k]) for k in ('ap30','ap50','ap70')),
        history_prefix_records_equal=True,first10_gt_hash_equal=True,
        nonwarmup_processed_agent_count_differences=sum(
            a['candidate_agents']!=b['processed_agents'] for a,b in zip(audits['sync'],audits['delay1'])
            if not b['warmup_ego_only']),
        historical_smoke_prediction_arrays_available=False,
        historical_source_config_checkpoint_hashes_available=False,
        per_frame_tp_fp_checks=2170*2*3*2,
        ranking_by_tp70_drop=sorted(scene_rows,key=lambda x:x['tp70_drop'],reverse=True),
        limitations=['Replays archived predictions, not new GPU inference.',
            'Per-scene AP is recomputed via global score sorting within that scene; full AP is not the average of scene AP.',
            'Equal prefix AP/GT/history records do not prove bitwise equal historical predictions or inputs.',
            'Scene TP losses localize the phenomenon but do not uniquely identify physical motion/alignment causes.'])
    (out/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (out/'prediction_sha256.json').write_text(json.dumps(npz_manifest,indent=2),encoding='utf8')
    with (out/'per_scene.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(scene_rows[0]));w.writeheader();w.writerows(scene_rows)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
