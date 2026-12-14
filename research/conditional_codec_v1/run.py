"""New Phase1 trainer/evaluator; original CoSDH sources are read-only imports."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from datetime import datetime

HERE=Path(__file__).resolve().parent
os.environ.setdefault('CUDA_VISIBLE_DEVICES','GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7')
import numpy as np
import torch
from torch.utils.data import DataLoader
from codec import PairCodec
from bridge import FrozenCoSDHPair
from pairs import PairDataset
from verify_release import verify


def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def source_hashes(root):
    return {p.relative_to(root).as_posix():sha(p) for p in (root/'opencood').rglob('*.py')}


def build(args,cfg,train=False,split='validate'):
    sys.path.insert(0,str(args.upstream_root))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils
    from opencood.data_utils.datasets import build_dataset
    h=load_yaml(str(args.model_dir/'config.yaml'))
    h['fusion']['core_method']='intermediatelate'
    h['noise_setting']={'add_noise':False}
    if 'box_align' in h:raise ValueError('Disable pose correction in baseline config, with explicit provenance')
    for k in ('root_dir','validate_dir','test_dir'):
        if not Path(h[k]).is_absolute():h[k]=str(args.upstream_root/h[k])
    if not train:h['validate_dir']=h['test_dir'] if split=='test' else h['validate_dir']
    if not Path(h['root_dir'] if train else h['validate_dir']).is_dir():
        raise FileNotFoundError('OPV2V '+('train' if train else split)+' dataset unavailable')
    model=train_utils.create_model(h)
    state=torch.load(args.model_dir/f"net_epoch{cfg['checkpoint_epoch']}.pth",map_location='cpu',weights_only=True)
    # Unlike legacy strict=False, fail if weights do not match the selected model.
    model.load_state_dict(state,strict=True)
    dataset=PairDataset(build_dataset(h,visualize=False,train=train))
    return h,model,dataset,train_utils.create_loss(h)


def loader(dataset,cfg,shuffle):
    return DataLoader(dataset,batch_size=1,shuffle=shuffle,num_workers=cfg['workers'],
                      collate_fn=dataset.collate,drop_last=False)


def gradient_report(codec):
    result={}
    for name,group in [('summary',codec.summaries),('encoder',codec.encoders),('decoder',codec.decoders)]:
        trainable=[p for p in group.parameters() if p.requires_grad]
        good=[p.grad for p in trainable if p.grad is not None]
        result[name]=dict(parameters=sum(p.numel() for p in trainable),
            nonzero_gradients=sum(bool(g.abs().sum()>0) for g in good),
            finite=all(bool(torch.isfinite(g).all()) for g in good))
        if trainable and (not good or not result[name]['finite'] or result[name]['nonzero_gradients']==0):
            raise AssertionError('Missing/invalid task gradient: '+name)
    return result


def losses(wrapper,data,criterion,device,max_batches,train=False,optimizer=None):
    from opencood.tools.train_utils import to_device
    wrapper.train(train);total=0.;count=0;skipped=0;gradients=None;bytes_total=0
    for batch in data:
        if batch is None:skipped+=1;continue
        if max_batches and count>=max_batches:break
        batch=to_device(batch,device)
        with torch.set_grad_enabled(train):
            pred=wrapper(batch['ego']);loss=criterion(pred,batch['ego']['label_dict'])
            if not torch.isfinite(loss):raise FloatingPointError('Detection loss')
            if train:
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if count==0:gradients=gradient_report(wrapper.codec)
                optimizer.step()
        total+=float(loss.detach());count+=1
        bytes_total+=wrapper.codec.last_ledger['transmitted_application_bytes']
        if count%100==0:print('batches:',count,'mean_loss:',total/count,flush=True)
    if not count:raise RuntimeError('No eligible two-agent samples')
    return dict(mean_detection_loss=total/count,batches=count,skipped_no_neighbor=skipped,
                application_bytes=bytes_total,gradients=gradients)


def evaluate(args,cfg,out):
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    records={};keys=None
    modes=['ego','full','cosdh_original']+list(PairCodec.MODES)
    for mode in modes:
        seed(cfg['seed']);h,base,dataset,criterion=build(args,cfg,split=args.split)
        codec=PairCodec(cfg,mode if mode in PairCodec.MODES else 'independent')
        wrapper=FrozenCoSDHPair(base,codec).to(cfg['device']).eval()
        if mode in PairCodec.MODES:
            if args.trained_dir is None:raise ValueError('--trained-dir required for real evaluation')
            state=torch.load(args.trained_dir/mode/'best.pth',map_location='cpu',weights_only=True)
            if state['mode']!=mode or state['config']!=cfg:raise ValueError('Codec checkpoint/config mismatch')
            codec.load_state_dict(state['codec'],strict=True)
        stats={t:dict(tp=[],fp=[],gt=0,score=[]) for t in (.3,.5,.7)}
        digest=hashlib.sha256();used=[];ledgers=[]
        dest=out/mode;dest.mkdir()
        with torch.no_grad(),(dest/'accounting.jsonl').open('w') as log:
            for index,batch in enumerate(loader(dataset,cfg,False)):
                if batch is None:continue
                if args.frames and len(used)>=args.frames:break
                batch=to_device(batch,cfg['device']);ego=batch['ego']
                if mode=='cosdh_original':
                    ego['_ego_flag']=True;pred=wrapper.perception(ego)
                else:pred=wrapper(ego,reference=mode if mode in ('ego','full') else None)
                boxes,scores=dataset.post_processor.post_process({'ego':ego},{'ego':pred},
                    confidence_beta=dataset.confidence_beta,confidence_threshold=dataset.confidence_threshold)
                gt=dataset.post_processor.generate_gt_bbx({'ego':ego},project_to_ego=False)
                digest.update(gt.detach().cpu().numpy().tobytes());used.append(index)
                for t in stats:eval_utils.caluclate_tp_fp(boxes,scores,gt,stats,t)
                if mode in PairCodec.MODES:
                    ledger=codec.last_ledger;ledgers.append(ledger);log.write(json.dumps(dict(frame=index,**ledger))+'\n')
        if keys is None:keys=used
        if used!=keys:raise AssertionError('Evaluation sample sets differ')
        ap=eval_utils.eval_final_results(stats,str(dest),infer_info=mode)
        records[mode]=dict(frames=len(used),gt_sha256=digest.hexdigest(),ap30=ap[0],ap50=ap[1],ap70=ap[2],
            mean_application_bytes=(sum(x['transmitted_application_bytes'] for x in ledgers)/len(ledgers)) if ledgers else None,
            cost_scope='Learned codecs share fixed total application budget. References not budget matched; original CoSDH mask rate is not actual wire bytes.')
        (dest/'result.json').write_text(json.dumps(records[mode],indent=2))
        print(mode,'AP70:',ap[2],flush=True)
    if len({r['gt_sha256'] for r in records.values()})!=1:raise AssertionError('GT differs')
    (out/'comparison.json').write_text(json.dumps(records,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['plan','smoke','train','evaluate'],default='plan')
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--upstream-root',type=Path,default=HERE.parents[2]/'CoSDH-main')
    p.add_argument('--model-dir',type=Path);p.add_argument('--output-dir',type=Path)
    p.add_argument('--trained-dir',type=Path);p.add_argument('--split',choices=['validate','test'],default='validate')
    p.add_argument('--frames',type=int,default=0)
    a=p.parse_args();cfg=json.loads(a.config.read_text());a.upstream_root=a.upstream_root.resolve()
    verify()
    if cfg['workers']!=0:raise ValueError('Phase1 audit requires workers=0')
    a.model_dir=(a.model_dir or a.upstream_root/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18').resolve()
    if a.task=='plan':print(json.dumps(dict(config=cfg,modes=PairCodec.MODES),indent=2));return
    if cfg['device']=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; run unit tests locally. No real dataset training claimed.')
    if a.task=='evaluate':
        if a.trained_dir is None:p.error('--trained-dir is required')
        sys.path.insert(0,str(a.upstream_root))
    out=(a.output_dir or HERE/'runs'/f'{a.task}_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    out.mkdir(parents=True,exist_ok=False)
    before=source_hashes(a.upstream_root)
    weight_hash=sha(a.model_dir/f"net_epoch{cfg['checkpoint_epoch']}.pth")
    if weight_hash!='2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2':
        raise ValueError('Expected frozen reproduction epoch26 checkpoint')
    provenance=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},config=cfg,
        checkpoint_sha256=weight_hash,
        baseline_config_sha256=sha(a.model_dir/'config.yaml'),upstream_source_sha256=before,
        new_source_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        scope='New conditional codec study; original perception frozen. Not a claimed reproduction of PragComm/RDcomm/RVQ-CP.')
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    if a.task=='evaluate':evaluate(a,cfg,out)
    else:
        summaries={};pair_manifests=[]
        for mode in PairCodec.MODES:
            seed(cfg['seed']);h,base,trainset,criterion=build(a,cfg,train=True)
            _,_,valset,_=build(a,cfg,train=False) #train/validation paths, never test
            codec=PairCodec(cfg,mode);wrapper=FrozenCoSDHPair(base,codec).to(cfg['device'])
            optimizer=torch.optim.Adam([p for p in codec.parameters() if p.requires_grad],
                lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            dest=out/mode;dest.mkdir();best=float('inf');last=None
            initial={k:v.clone() for k,v in codec.state_dict().items()}
            with (dest/'epochs.jsonl').open('w') as log:
                for epoch in range(1 if a.task=='smoke' else cfg['epochs']):
                    seed(cfg['seed']+epoch)
                    tr=losses(wrapper,loader(trainset,cfg,True),criterion,cfg['device'],
                              1 if a.task=='smoke' else cfg['max_train_batches'],True,optimizer)
                    seed(cfg['seed'])
                    va=losses(wrapper,loader(valset,cfg,False),criterion,cfg['device'],
                              1 if a.task=='smoke' else cfg['max_val_batches'])
                    row=dict(epoch=epoch,train=tr,validate=va);log.write(json.dumps(row)+'\n');log.flush()
                    state=dict(codec=codec.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,config=cfg,mode=mode)
                    torch.save(state,dest/'last.pth')
                    if va['mean_detection_loss']<best:best=va['mean_detection_loss'];torch.save(state,dest/'best.pth')
                    print(mode,'epoch',epoch,'train',tr['mean_detection_loss'],'val',va['mean_detection_loss'],flush=True)
                    last=row
            assert any(not torch.equal(initial[k].cpu(),v.cpu()) for k,v in codec.state_dict().items()),'No update'
            assert all(p.grad is None for p in base.parameters()),'Frozen backbone received parameter gradients'
            summaries[mode]=last
            pair_file=dest/'pair_indices.json'
            pair_file.write_text(json.dumps(dict(train=trainset.audit,validate=valset.audit),sort_keys=True))
            pair_manifests.append(sha(pair_file))
            (dest/'parameters.json').write_text(json.dumps(dict(trainable=sum(p.numel() for p in codec.parameters() if p.requires_grad),
                frozen=sum(p.numel() for p in base.parameters()),ledger=codec.last_ledger),indent=2))
        if len(set(pair_manifests))!=1:raise AssertionError('Directed pair/sample sets differ across modes')
        (out/'result.json').write_text(json.dumps(dict(task=a.task,results=summaries,pair_manifest_sha256=pair_manifests[0],
            status='MODULE_REAL_DATA_SMOKE_ONLY' if a.task=='smoke' else 'CODEC_TRAINING_COMPLETED_NOT_AP_EVALUATED'),indent=2))
    if source_hashes(a.upstream_root)!=before:raise AssertionError('Upstream source changed')
    print('PHASE1_'+a.task.upper()+'_COMPLETED',out)


if __name__=='__main__':main()
