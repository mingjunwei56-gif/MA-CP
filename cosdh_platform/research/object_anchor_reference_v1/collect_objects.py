"""Strict local detector summaries alongside an unchanged pilot replay."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import statistics
import sys
import time
from zipfile import ZipFile,ZIP_STORED
import numpy as np

from object_codec import encode,decode
from local_detection import singleton,fingerprint,predict,preserve_random_state,postprocess_contract
from object_release import HERE,ROOT,verify,sha

GEOMETRY=HERE.parent/'anchor_geometry_patch_v1';PILOT=HERE.parent/'anchor_reliability_data_v1'
sys.path.insert(0,str(GEOMETRY))
from capture import reference_check,compare_archive

CHECKPOINT='2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2'


def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


class ObjectObserver:
    def __init__(self,plan,archive):
        self.plan={(s['official_source'],s['dataset_index']):s for s in plan['samples']};self.archive=archive
        self.active=None;self.frames=set();self.stored={};self.records=[];self.counts=Counter();self.contract=None;self.anchor_hash=None
    def begin(self,source,index,condition,postprocessor):
        key=(source,index,condition)
        if key in self.frames or condition not in ('clean','pose_mixture'):raise ValueError('Duplicate/unknown object observation')
        if self.active is not None and not self.active['completed']:raise AssertionError('Previous detector frame incomplete')
        contract=postprocess_contract(postprocessor)
        if self.contract is None:self.contract=contract
        elif self.contract!=contract:raise AssertionError('Local postprocess settings changed across conditions/scenes')
        self.active=dict(item=self.plan[(source,index)],condition=condition,key=key,postprocessor=postprocessor,completed=False)
    def before_forward(self,model,batch):
        import torch
        a=self.active
        if a is None or a['completed']:raise AssertionError('No fresh planned detector frame')
        ego=batch['ego'];ids=[str(i) for i in ego['cav_id_list']]
        if len(ids)!=int(ego['record_len'][0]):raise AssertionError('Local agent order differs')
        anchor=ego['anchor_box'].detach().cpu().numpy()
        anchor_hash=hashlib.sha256(str(anchor.dtype).encode()+str(anchor.shape).encode()+anchor.tobytes()).hexdigest()
        if self.anchor_hash is None:self.anchor_hash=anchor_hash
        elif self.anchor_hash!=anchor_hash:raise AssertionError('Preprovisioned decoder anchors changed')
        item=a['item'];frame_token=hashlib.sha256(json.dumps([item['official_source'],item['scene_id'],item['timestamp_key']]).encode()).hexdigest()
        with preserve_random_state():
            for index,agent in enumerate(ids):
                data=singleton(ego,index);input_hash=fingerprint(data)
                identity=[item['official_source'],item['scene_id'],item['dataset_index'],agent]
                rid=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
                if a['condition']=='pose_mixture':
                    if rid not in self.stored or self.stored[rid]['input_sha256']!=input_hash:raise AssertionError('Clean/noisy own-voxel detector input differs')
                    self.counts['cached_input_verifications']+=1
                    continue
                if rid in self.stored:raise AssertionError('Duplicate local detector summary')
                if ego['anchor_box'].is_cuda:torch.cuda.synchronize()
                start=time.perf_counter();boxes,scores,ran=predict(model,data,ego['anchor_box'],a['postprocessor'])
                if ego['anchor_box'].is_cuda:torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                packet=encode(boxes,scores,agent_id=agent,frame_token=frame_token,checkpoint=CHECKPOINT)
                decoded_boxes,decoded_scores=decode(packet,agent_id=agent,frame_token=frame_token,checkpoint=CHECKPOINT)
                if boxes.tobytes()!=decoded_boxes.tobytes() or scores.tobytes()!=decoded_scores.tobytes():raise AssertionError('Object FP32 packet bits differ')
                self.archive.writestr(rid+'.bin',packet)
                arrays=BytesIO();np.savez_compressed(arrays,box_corners=decoded_boxes,scores=decoded_scores,centers=decoded_boxes.astype(float).mean(axis=1))
                self.archive.writestr(rid+'.npz',arrays.getvalue())
                record=dict(record_id=rid,metadata=dict(item,agent_id=agent,is_ego=index==0),frame_token=frame_token,input_sha256=input_hash,
                    packet_sha256=hashlib.sha256(packet).hexdigest(),objects=len(scores),application_bytes=len(packet),payload_bytes=len(scores)*100,
                    independent_detector_forward=ran,detector_wall_seconds=elapsed)
                self.stored[rid]=record;self.records.append(record);self.counts['local_agent_frames']+=1;self.counts['detector_forwards']+=int(ran)
                self.counts['empty_voxel_inputs']+=int(not ran);self.counts['object_count']+=len(scores);self.counts['fp32_verified_packets']+=1
        self.frames.add(a['key']);a['completed']=True
        if a['condition']=='clean' and sum(k[2]=='clean' for k in self.frames)%8==0:print('Object local data:',sum(k[2]=='clean' for k in self.frames),'base frames;',self.counts['local_agent_frames'],'agent frames',flush=True)
    def finish(self,plan):
        expected={(s['official_source'],s['dataset_index'],c) for s in plan['samples'] for c in plan['conditions']}
        if self.frames!=expected or self.counts['cached_input_verifications']!=len(self.records):raise AssertionError('Object capture coverage/cache verification differs')


def instrument_api(original_api,observer,restorations):
    api=original_api();dataset_class=api.DiagnosticDataset;old_extract=api.pilot.extract
    class ObservedDataset(dataset_class):
        def __init__(self,base,settings):
            if base.proj_first:raise ValueError('Object summaries require original agent-local point clouds')
            super().__init__(base,settings);self.object_source=Path(base.root_dir).name;self.object_postprocessor=base.post_processor
        def __getitem__(self,index):
            condition='clean' if self.pose.position_std==self.pose.yaw_std==0 else 'pose_mixture'
            observer.begin(self.object_source,index,condition,self.object_postprocessor)
            return super().__getitem__(index)
    def extract(model,batch):
        # Extra local forwards happen BEFORE the original compressor observer
        # installs its hook, so it still observes exactly one original forward.
        observer.before_forward(model,batch)
        return old_extract(model,batch)
    api.DiagnosticDataset=ObservedDataset;api.pilot.extract=extract;restorations.append((api.pilot,'extract',old_extract));return api


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--task',choices=('plan','collect'),default='plan')
    parser.add_argument('--reference-run',type=Path,default=PILOT/'runs/pilot_20261207_061436');parser.add_argument('--output-dir',type=Path);args=parser.parse_args()
    if args.task=='collect' and os.environ.get('PYTHONHASHSEED')!='0':
        os.execve(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED='0'))
    release=verify();reference=args.reference_run.resolve();source_result,plan=reference_check(reference)
    expected_agents=plan['base_frames']+source_result['sample_count']//2
    if args.task=='plan':
        print('OBJECT_ANCHOR_PLAN_OK base_frames:',plan['base_frames'],'original_feature_passes:',plan['observation_passes'],'additional_singleton_passes_at_most:',expected_agents)
        print('Frozen epoch26 local detection; no graph optimization/training/AP. No synthetic timestamp-to-ms conversion.');return
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7');os.environ['MPLBACKEND']='Agg'
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Object capture requires server CUDA; no model/output created')
    before={p.name:sha(p) for p in reference.iterdir() if p.is_file()};sys.path.insert(0,str(PILOT));import collect_samples as original
    if original.HERE!=PILOT or original.ROOT!=ROOT:raise RuntimeError('Wrong original collector module')
    out=(args.output_dir or HERE/'runs'/('capture_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out==reference or reference in out.parents:raise ValueError('Output must be outside reference evidence')
    out.mkdir(parents=True,exist_ok=False);old_api=original.reference_api;restorations=[]
    with ZipFile(out/'local_object_summaries.zip','x',compression=ZIP_STORED) as archive:
        observer=ObjectObserver(plan,archive);original.reference_api=lambda:instrument_api(old_api,observer,restorations);argv=sys.argv[:]
        try:
            sys.argv=[str(PILOT/'collect_samples.py'),'--task','collect','--dataset-root',plan['dataset_root'],'--output-dir',str(out/'reproduced_pilot')];original.main()
        finally:
            sys.argv=argv;original.reference_api=old_api
            for module,name,value in restorations:setattr(module,name,value)
        observer.finish(plan)
    reproduced=out/'reproduced_pilot'
    for name in ('plan.json','observables.jsonl','labels.jsonl','feature_schema.json','provenance.json'):
        if (reference/name).read_bytes()!=(reproduced/name).read_bytes():raise AssertionError('Original pilot file differs: '+name)
    archive_checks={n:compare_archive(reference/n,reproduced/n) for n in ('observations.zip','evaluation_only.zip')}
    reproduced_result=json.loads((reproduced/'result.json').read_text(encoding='utf-8'))
    for key,value in source_result.items():
        if key!='files_sha256' and reproduced_result[key]!=value:raise AssertionError('Original result field differs: '+key)
    if len(observer.records)!=expected_agents:raise AssertionError('Object local agent-frame count differs')
    if before!={p.name:sha(p) for p in reference.iterdir() if p.is_file()} or verify()!=release:raise AssertionError('Original evidence/source changed')
    with (out/'local_object_index.jsonl').open('x',encoding='utf-8') as f:
        for record in observer.records:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    sizes=[r['objects'] for r in observer.records];messages={}
    for r in observer.records:
        m=r['metadata'];messages[(m['official_source'],m['scene_id'],m['dataset_index'],m['agent_id'])]=r
    potential_feedback=0
    for line in (reproduced/'observables.jsonl').read_text(encoding='utf-8').splitlines():
        m=json.loads(line)['metadata'];potential_feedback+=messages[(m['official_source'],m['scene_id'],m['dataset_index'],m['receiver_id'])]['application_bytes']
    result=dict(status='OBJECT_ANCHOR_CAPTURE_COMPLETED',base_frames=plan['base_frames'],original_observation_passes=len(observer.frames),
        local_agent_frames=len(observer.records),local_counts=dict(observer.counts),postprocess=observer.contract,decoder_anchor_sha256=observer.anchor_hash,objects_per_agent=dict(min=min(sizes),p50=float(statistics.median(sizes)),mean=statistics.mean(sizes),max=max(sizes)),
        frames_without_detections=sum(n==0 for n in sizes),source_input_sha256=before,source_sha256=release,checkpoint_sha256=CHECKPOINT,
        original_bitwise_verified_remote_samples=source_result['sample_count'],archive_checks=archive_checks,clean_noisy_local_input_bitwise=True,
        encoded_receiver_feedback_bytes_if_unicast_for_all_experiment_routes=potential_feedback,experiment_remote_route_observations=source_result['sample_count'],
        files_sha256={n:sha(out/n) for n in ('local_object_summaries.zip','local_object_index.jsonl')},training=False,AP_evaluated=False,graph_optimization=False,
        scope='Data/reference capture only, not a new validated method or matched-object result. Strict own-voxel local detection reuses frozen CoSDH intermediate-late branch and original postprocessor, identity local decode. Extra local forwards charged as compute; noisy condition verifies identical local inputs and reuses cached clean predictions, not a second independent prediction test. Classification score is not localization covariance. Full FP32 corners+score actual codec,100 bytes/object plus framing; potential feedback byte audit only, no sockets, synchronization, correction/feature/ACK/session/radio costs or net-saving claim. Dataset frame keys opaque, no assumed physical frame period. Original explored scenes, not untouched testing.')
    save(out/'result.json',result)
    print(result['status'],'base_frames:',result['base_frames'],'local_agent_frames:',result['local_agent_frames'],'original_bitwise:',result['original_bitwise_verified_remote_samples'])
    print('extra_detector_forwards:',observer.counts['detector_forwards'],'cache_input_checks:',observer.counts['cached_input_verifications'],'objects_per_agent:',result['objects_per_agent'])
    print('full_result:',out/'result.json')


if __name__=='__main__':main()
