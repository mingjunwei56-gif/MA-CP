"""Read-only raw ZIP annotations/motion and stratified point support; no inference."""
import csv,hashlib,json,sys,zipfile
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from analyze_saved import HERE,ROOT,PLATFORM
from analyze_failure_modes import matches
sys.path.insert(0,str(ROOT/'cosdh_platform/evidence/pdf_deps'))
import yaml
sys.path.insert(0,str(PLATFORM))
from check_history_geometry import world_matrix

ARCHIVE=Path('E:/MA-SemCom/downloads/test-012.zip')

class AnnotationLoader(yaml.CSafeLoader):pass
AnnotationLoader.add_constructor('tag:yaml.org,2002:python/tuple',lambda loader,node:tuple(loader.construct_sequence(node,deep=True)))
def dtype_node(loader,node):
    value=loader.construct_mapping(node,deep=True)
    dtype=np.dtype(value['args'][0])
    if dtype.hasobject:raise ValueError('Object dtype disallowed')
    return dtype
def scalar_node(loader,node):
    dtype,buffer=loader.construct_sequence(node,deep=True)
    if dtype.hasobject or len(buffer)!=dtype.itemsize:raise ValueError('Unexpected numpy scalar')
    return np.frombuffer(buffer,dtype=dtype,count=1)[0].item()
AnnotationLoader.add_constructor('tag:yaml.org,2002:python/object/apply:numpy.dtype',dtype_node)
AnnotationLoader.add_constructor('tag:yaml.org,2002:python/object/apply:numpy.core.multiarray.scalar',scalar_node)

def object_center(o):return np.asarray(o['location'])+np.asarray(o.get('center',[0,0,0]))

def point_counts(points,boxes):
    counts=[]
    for b in boxes:
        axes=np.stack([b[1]-b[0],b[3]-b[0],b[4]-b[0]],axis=1)
        coeff=(points-b[0])@np.linalg.inv(axes).T
        counts.append(int(np.sum(np.all((coeff>=-1e-5)&(coeff<=1+1e-5),axis=1))))
    return np.array(counts)

def read_ascii_pcd(data):
    marker=b'DATA ascii\n'
    if marker not in data:raise ValueError('Expected ASCII PCD, no unverified alternate parser')
    header,body=data.split(marker,1)
    assert b'FIELDS x y z rgb' in header
    expected=int(next(x.split()[1] for x in header.splitlines() if x.startswith(b'POINTS ')))
    points=np.fromstring(body.decode('ascii'),sep=' ',dtype=np.float32).reshape(-1,4)
    assert len(points)==expected
    return points[:,:3]

def bins(x,edges,labels):
    return labels[int(np.searchsorted(edges,x,side='right'))]

def main():
    out=HERE/'scene_factors'
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    audit=[json.loads(x) for x in (PLATFORM/'runs/029_delay1_diagnostics/history_audit.jsonl').read_text().splitlines()]
    manifest=json.loads((PLATFORM/'opv2v_test_manifest.json').read_text())['scene_details']
    lost=defaultdict(set)
    for r in csv.DictReader((HERE/'failure_modes/lost_gt_diagnostics.csv').open(encoding='utf-8-sig')):
        lost[int(r['frame'])].add(int(r['gt_index_in_frame']))
    # Sample independently of outcomes: four evenly spaced nonwarmup frames per scene, plus first nine nonwarmup frames.
    sample=set(range(1,10))
    for s in range(16):
        ids=[r['frame'] for r in audit if r['scenario_index']==s and not r['warmup_ego_only']]
        sample.update(ids[int(k)] for k in np.linspace(0,len(ids)-1,4).round().astype(int))
    rows=[];rawhash={};mapping=Counter();z=zipfile.ZipFile(ARCHIVE)
    all_names=z.namelist()
    agent_lists={s:sorted({n.split('/')[2] for n in all_names if n.startswith('test/'+s+'/') and n.endswith('.yaml') and len(n.split('/'))==4}) for s in [x['scene_id'] for x in manifest]}
    def params(scene,key):
        result={}
        for agent in agent_lists[scene][:5]:
            name=f'test/{scene}/{agent}/{key}.yaml'
            data=z.read(name);rawhash[name]=hashlib.sha256(data).hexdigest()
            result[agent]=yaml.load(data,Loader=AnnotationLoader)
        return result
    def merged(p):
        d={}
        for a,v in p.items():d.update({str(k):o for k,o in v['vehicles'].items()})
        return d
    previous=None;prevscene=None
    for i,a in enumerate(audit):
        s=a['scenario_index'];scene=manifest[s]['scene_id'];ego=manifest[s]['reference_ego']
        current=params(scene,a['current_key']);objects=merged(current)
        old={} if a['warmup_ego_only'] else merged(previous)
        assert not old or prevscene==s
        world=world_matrix(current[ego]['lidar_pose'])
        with np.load(PLATFORM/'runs/028_sync_diagnostics/predictions'/f'{i:06d}.npz') as p:
            gt=p['gt_boxes'];syn,_=matches(p['pred_boxes'],p['pred_scores'],gt)
            gc=gt.mean(axis=1);gw=gc@world[:3,:3].T+world[:3,3]
        ids=list(objects);centers=np.array([object_center(objects[k]) for k in ids])
        dd=np.linalg.norm(gw[:,None,:]-centers[None,:,:],axis=2)
        best=np.argmin(dd,axis=1)
        counts={}
        if i in sample:
            for agent,par in current.items():
                distance=np.linalg.norm(np.asarray(par['lidar_pose'][:2])-np.asarray(current[ego]['lidar_pose'][:2]))
                if agent!=ego and distance>70:continue
                name=f'test/{scene}/{agent}/{a["current_key"]}.pcd';data=z.read(name)
                rawhash[name]=hashlib.sha256(data).hexdigest();points=read_ascii_pcd(data)
                remote=world_matrix(par['lidar_pose']);transform=np.linalg.inv(remote)@world
                local_boxes=gt@transform[:3,:3].T+transform[:3,3]
                counts[agent]=point_counts(points,local_boxes)
        for g in range(len(gt)):
            err=float(dd[g,best[g]]);objid=ids[best[g]];motion=None
            if err<.02:
                mapping['matched_current_annotation']+=1
                if objid in old:motion=float(np.linalg.norm(object_center(objects[objid])[:2]-object_center(old[objid])[:2]))
            else:mapping['unmatched_current_annotation']+=1
            row=dict(frame=i,scene=s,scene_id=scene,gt_index=g,distance_m=float(np.linalg.norm(gc[g,:2])),
                     sync_tp70=g in syn[.7],lost_tp70=g in lost[i],warmup=a['warmup_ego_only'],
                     annotation_center_error_m=err,object_id=objid if err<.02 else '',motion_xy_m=motion,
                     point_sample=i in sample,ego_points=int(counts[ego][g]) if ego in counts else None,
                     max_remote_points=max((int(v[g]) for k,v in counts.items() if k!=ego),default=0) if counts else None)
            rows.append(row)
        previous=current;prevscene=s
        if (i+1)%300==0:print('Raw scene factors',i+1,flush=True)
    groups=defaultdict(Counter)
    for r in rows:
        if r['warmup'] or not r['sync_tp70']:continue
        keys=[('distance',bins(r['distance_m'],[20,40,70],['0-20m','20-40m','40-70m','70m+']))]
        if r['motion_xy_m'] is not None:keys.append(('motion',bins(r['motion_xy_m'],[.1,.3,.6,1.],['<0.1m','0.1-0.3m','0.3-0.6m','0.6-1.0m','1.0m+'])))
        if r['point_sample']:
            keys.append(('ego_points',bins(r['ego_points'],[1,5,20],['0','1-4','5-19','20+'])))
            if r['ego_points']<5:
                keys.append(('sparse_ego_remote_support','remote>=5' if r['max_remote_points']>=5 else 'remote<5'))
        for kind,key in keys:
            groups[kind,key]['sync_tp70']+=1;groups[kind,key]['lost']+=r['lost_tp70']
    grouped=[dict(factor=k[0],group=k[1],**dict(v),lost_fraction=v['lost']/v['sync_tp70']) for k,v in groups.items()]
    with (out/'per_target.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(status='RAW_SCENE_FACTORS_DIAGNOSTIC',archive=str(ARCHIVE),archive_bytes=ARCHIVE.stat().st_size,
        frames=2170,point_sample_frames=sorted(sample),point_sample_rule='4 evenly spaced nonwarmup frames per scene + first9; selected without looking at outcomes',
        annotation_mapping=dict(mapping),groups=grouped,
        limitations=['Factors are observational, confounded by scene/distance/motion; not causal AP contribution.',
            'Box point count is observation support, not a verified occlusion label. Raw current clouds, not necessarily preprocessed voxel availability.',
            'Motion is adjacent raw annotation world-center displacement, not speed; physical sampling interval unknown.',
            'Point support sampled; motion and target distances span all frames. Warmup excluded from loss rates.',
            'Only baseline-correct IoU0.7 target observations form denominators; repeated objects across frames are not independent samples.'])
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    (out/'raw_member_sha256.json').write_text(json.dumps(rawhash,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
