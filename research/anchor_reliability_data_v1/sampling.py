"""Scene-disjoint pilot manifest from filenames only; no annotation content."""
import hashlib
from pathlib import Path

SETTINGS=dict(seed=303,fit_scenes=4,calibration_scenes=2,module_holdout_scenes=2,
    frames_per_scene=8,history_margin=5,max_cav=5)


def inventory(root):
    root=Path(root).resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    scenes=[];end=0
    for scene in sorted(p for p in root.iterdir() if p.is_dir()):
        agents=sorted(p.name for p in scene.iterdir() if p.is_dir())
        if not agents or any(not a.lstrip('-').isdigit() for a in agents):raise ValueError('Unexpected agent folders: '+str(scene))
        if int(agents[0])<0:agents=agents[1:]+agents[:1] # Match original eval ordering.
        agents=agents[:SETTINGS['max_cav']]
        keys={a:sorted(p.stem for p in (scene/a).iterdir() if p.is_file() and p.suffix=='.yaml' and 'additional' not in p.name) for a in agents}
        reference=keys[agents[0]]
        common=set(reference)
        for a in agents[1:]:common.intersection_update(keys[a])
        eligible=[i for i,key in enumerate(reference) if i>=SETTINGS['history_margin'] and key in common]
        scenes.append(dict(scene_id=scene.name,reference_ego=agents[0],agents=agents,start_index=end,
            end_index=end+len(reference),reference_frames=len(reference),reference_keys=reference,eligible_positions=eligible))
        end+=len(reference)
    if not scenes:raise ValueError('No scenes: '+str(root))
    return dict(root=str(root),scenes=scenes,frames=end)


def priority(source,scene):
    return hashlib.sha256(f"{SETTINGS['seed']}:{source}:{scene['scene_id']}".encode()).hexdigest()


def make_plan(dataset_root, *, check_pcd=True):
    dataset_root=Path(dataset_root).resolve()
    inventories={name:inventory(dataset_root/name) for name in ('train','validate','test')}
    scene_sets={name:{s['scene_id'] for s in value['scenes']} for name,value in inventories.items()}
    for a,b in (('train','validate'),('train','test'),('validate','test')):
        if scene_sets[a]&scene_sets[b]:raise ValueError('Official scene split overlap: '+a+'/'+b)
    def eligible(source):
        return sorted([s for s in inventories[source]['scenes'] if len(s['agents'])>=2 and len(s['eligible_positions'])>=SETTINGS['frames_per_scene']],key=lambda s:priority(source,s))
    train,validation=eligible('train'),eligible('validate')
    required=SETTINGS['fit_scenes']+SETTINGS['module_holdout_scenes']
    if len(train)<required or len(validation)<SETTINGS['calibration_scenes']:
        raise ValueError('Not enough eligible train/validate scenes; do not silently shrink the design')
    roles=dict(fit=('train',train[:SETTINGS['fit_scenes']]),
        calibration=('validate',validation[:SETTINGS['calibration_scenes']]),
        module_holdout=('train',train[SETTINGS['fit_scenes']:required]))
    samples=[];selected_scenes={}
    for role,(source,scenes) in roles.items():
        selected_scenes[role]=[s['scene_id'] for s in scenes]
        for scene in scenes:
            positions=scene['eligible_positions'];n=SETTINGS['frames_per_scene']
            selected=[positions[round(k*(len(positions)-1)/(n-1))] for k in range(n)]
            if len(set(selected))!=n:raise AssertionError('Frame sampling duplicated positions')
            for position in selected:
                key=scene['reference_keys'][position]
                if check_pcd:
                    for agent in scene['agents']:
                        path=dataset_root/source/scene['scene_id']/agent/(key+'.pcd')
                        if not path.is_file():raise FileNotFoundError(path)
                samples.append(dict(role=role,official_source=source,scene_id=scene['scene_id'],
                    dataset_index=scene['start_index']+position,scene_position=position,timestamp_key=key,
                    reference_ego=scene['reference_ego'],agents=scene['agents']))
    return dict(schema='reliability-scene-pilot-plan-v1',settings=SETTINGS,dataset_root=str(dataset_root),
        inventories=inventories,selected_scenes=selected_scenes,samples=samples,
        base_frames=len(samples),observation_passes=len(samples)*2,
        conditions=['clean','pose_mixture'],age_frames=0,
        official_test_sampled=False,training=False,
        interpretation=dict(module_holdout='Disjoint for NEW reliability module only. Frozen CoSDH may have seen these official training scenes.',
            calibration='Official validation, already used for previous codec/model studies; not untouched final test.',
            official_test='Previously evaluated2170/2090-frame benchmark, excluded entirely from this pilot.',
            final_external_independent_validation='Not yet available; not claimed'))
