"""Receiver-request-driven exact latent updates, including decoder dependencies.

Demand is an explicitly serialized receiver-grid bitmap. Confidence/supply and
pose signaling remain ideal inherited metadata; not a complete radio protocol.
"""
import struct
import numpy as np
import torch
import torch.nn.functional as F
from incremental_codec import IncrementalSession, HEADER, canonical, vectors

REQUEST=struct.Struct('<4sIII')


def serialize_request(mask,frame):
    mask=np.asarray(mask,dtype=bool)
    assert mask.ndim==2
    h,w=mask.shape
    message=REQUEST.pack(b'RQ01',h,w,frame)+np.packbits(mask.reshape(-1),bitorder='little').tobytes()
    magic,rh,rw,rf=REQUEST.unpack_from(message)
    assert (magic,rh,rw,rf)==(b'RQ01',h,w,frame)
    restored=np.unpackbits(np.frombuffer(message,dtype=np.uint8,offset=REQUEST.size),bitorder='little')[:h*w].reshape(h,w).copy()
    assert np.array_equal(mask,restored)
    return restored,len(message)


def required_latent_mask(receiver_request,affine,shape,radius=2):
    """Reverse bilinear-warp support, then expand by decoder receptive radius.

Gradient is only for an artificial single-channel grid; no detector training.
"""
    h,w=shape;n=affine.shape[0]
    with torch.enable_grad():
        dummy=torch.ones((n,1,h,w),device=affine.device,dtype=affine.dtype,requires_grad=True)
        grid=F.affine_grid(affine,[n,1,h,w],align_corners=False).to(dummy)
        warped=F.grid_sample(dummy,grid,align_corners=False,padding_mode='zeros',mode='bilinear')
        selected=(warped*receiver_request).sum()
        dependency=torch.autograd.grad(selected,dummy)[0]>0
    return F.max_pool2d(dependency.to(affine.dtype),2*radius+1,stride=1,padding=radius)>0


class DemandIncrementalTransport:
    def __init__(self,model,session_factory=IncrementalSession):
        self.model=model;self.enabled=True;self.is_ego=False;self.ids=[]
        self.session_factory=session_factory
        self.frame=None;self.scene=None;self.session=session_factory()
        self.latents={};self.request=None;self.request_counted=False
        self.events=[];self.max_requested_difference=0.
        self.capture_udp_snapshots=False;self.snapshot_key=None;self.snapshots=[];self.snapshot_frames=[]
        self.deadline_audit='off';self.deadline_first_late=False
        self.delivery_trace=None
        self.totals=dict(messages=0,full_messages=0,delta_messages=0,data_bytes=0,
                         ack_bytes=0,nack_bytes=0,failed_delta_bytes=0,total_application_bytes=0,
                         full_reference_bytes=0,masked_full_reference_bytes=0,
                         positions=0,forced_refreshes=0,bitwise_verified_messages=0,
                         demand_request_bytes=0,demand_request_messages=0,
                         required_latent_positions=0,all_latent_positions=0)
        self.handles=[model.register_forward_pre_hook(self.before_model)]
        for scale,compressor in enumerate(model.naive_compressor_list):
            decoder=compressor.decoder
            # Dependency calculation is valid for this specific local decoder.
            convs=[layer for layer in decoder if isinstance(layer,torch.nn.Conv2d)]
            assert len(convs)==2 and all(layer.kernel_size==(3,3) and layer.stride==(1,1) and layer.padding==(1,1) and layer.dilation==(1,1) for layer in convs)
            assert all(isinstance(layer,(torch.nn.Conv2d,torch.nn.BatchNorm2d,torch.nn.ReLU)) for layer in decoder)
            assert all(layer.track_running_stats for layer in decoder if isinstance(layer,torch.nn.BatchNorm2d))
            assert not model.training
            def save(module,inputs,output,scale=scale):
                if self.enabled and self.is_ego:self.latents[scale]=output.detach()
            self.handles.append(compressor.encoder.register_forward_hook(save))
            fusion=model.fusion_net[scale]
            assert not fusion.fully and fusion.fuse_modules.__class__.__name__=='MaxFusion'
            def replace(module,inputs,scale=scale):
                return self.before_fusion(inputs,scale)
            self.handles.append(fusion.register_forward_pre_hook(replace))

    def begin_frame(self,index,scene):
        if self.frame is not None and index!=self.frame+1:raise ValueError('Sequential frames required')
        if scene!=self.scene:
            if hasattr(self.session,'close'):self.session.close()
            self.session=self.session_factory();self.scene=scene
        self.frame=index;self.request=None;self.request_counted=False

    def before_model(self,module,inputs):
        self.is_ego=bool(inputs[0].get('_ego_flag',True))
        self.ids=[str(x) for x in inputs[0]['cav_id_list']]

    def before_fusion(self,inputs,scale):
        if not self.enabled or not self.is_ego:return
        x,psm,record_len,affine,req,*rest=inputs
        assert req is not None and len(record_len)==1 and int(record_len[0])==len(x)==len(self.ids)
        assert x.dtype==torch.float32 and not self.model.training
        n,c,h,w=x.shape
        if self.request is None:
            raw=req[0,0].detach().cpu().numpy()
            assert np.all((raw==0)|(raw==1))
            bitmap,size=serialize_request(raw,self.frame)
            self.request=torch.as_tensor(bitmap,device=x.device,dtype=x.dtype)[None,None]
            # Conservative unicast feedback per sender, shared across all scales.
            request_bytes=size*(n-1)
            self.totals['demand_request_bytes']+=request_bytes
            self.totals['demand_request_messages']+=n-1
            self.totals['total_application_bytes']+=request_bytes
        desired=F.interpolate(self.request,size=(h,w),mode='nearest')
        mask=required_latent_mask(desired,affine[0,0,:n],(h,w))
        latent=self.latents[scale].to(torch.float16)
        assert latent.shape[0]==n and latent.shape[-2:]==(h,w)
        restored_latent=latent.clone()
        keep=[0]
        for slot in range(1,n):
            a=latent[slot].cpu().numpy()
            requested=np.where(mask[slot].cpu().numpy(),a,np.float16(0)).astype(np.float16)
            key=(str(self.scene),self.ids[slot],self.ids[0],int(scale))
            if self.capture_udp_snapshots:
                if self.snapshot_key is None:self.snapshot_key=key
                if key==self.snapshot_key:
                    self.snapshots.append(requested.copy());self.snapshot_frames.append(self.frame)
            recovered,stats=self.session.transmit(key,requested)
            if self.delivery_trace is not None:
                from deadline_delivery import DeadlineDelivery
                timing=self.delivery_trace.lookup(self.scene,self.frame,self.ids[slot],self.ids[0],scale,stats)
                gate=DeadlineDelivery(self.delivery_trace.metadata['source'])
                gate.register(self.frame,timing['generated_ms'],timing['deadline_ms'],[key])
                gate.completed(self.frame,key,stats['version'],timing['completed_ms'],True)
                used,_=gate.decide(self.frame,timing['deadline_ms'])
                stats.update(delivery_generated_ms=timing['generated_ms'],
                             delivery_completed_ms=timing['completed_ms'],
                             delivery_deadline_ms=timing['deadline_ms'],delivery_used=key in used)
                if key in used:keep.append(slot)
            elif self.deadline_audit!='off':
                from deadline_delivery import DeadlineDelivery
                gate=DeadlineDelivery('Synthetic fusion eligibility audit, ordinal 0/1/2 test times; not measured milliseconds or deployment timing')
                gate.register(self.frame,0.,1.,[key])
                late=self.deadline_audit=='first_late' and not self.deadline_first_late
                if late:self.deadline_first_late=True
                gate.completed(self.frame,key,stats['version'],2. if late else 0.,True)
                used,_=gate.decide(self.frame,1.)
                stats['deadline_audit_used']=key in used
                stats['deadline_audit_late']=late
                if key in used:keep.append(slot)
            else:keep.append(slot)
            restored_latent[slot]=torch.from_numpy(recovered).to(x.device)
            unmasked=vectors(canonical(a))
            reference=HEADER.size+int(np.count_nonzero(np.any(unmasked!=0,axis=1)))*(4+2*a.shape[0])
            masked_reference=stats['full_reference_bytes']
            stats['full_reference_bytes']=reference
            stats['masked_full_reference_bytes']=masked_reference
            required=int(mask[slot].sum().item())
            self.totals['messages']+=1;self.totals[stats['mode']+'_messages']+=1
            self.totals['forced_refreshes']+=int(stats['forced_refresh'])
            self.totals['bitwise_verified_messages']+=1
            self.totals['required_latent_positions']+=required
            self.totals['all_latent_positions']+=h*w
            for key_name in ('data_bytes','ack_bytes','nack_bytes','failed_delta_bytes',
                             'total_application_bytes','full_reference_bytes','masked_full_reference_bytes','positions'):
                self.totals[key_name]+=stats[key_name]
            self.events.append(dict(frame=self.frame,scene=self.scene,sender=self.ids[slot],receiver=self.ids[0],
                                    scale=scale,required_latent_positions=required,all_latent_positions=h*w,**stats))
        # Same batch shape as original decoder to minimize numerical differences.
        reconstructed=self.model.naive_compressor_list[scale].decoder(restored_latent.to(x.dtype))
        from opencood.models.sub_modules.torch_transformation_utils import warp_affine_simple
        before=warp_affine_simple(x,affine[0,0,:n],(h,w))*desired
        after=warp_affine_simple(reconstructed,affine[0,0,:n],(h,w))*desired
        difference=float((before-after).abs().max().item())
        self.max_requested_difference=max(self.max_requested_difference,difference)
        if not torch.allclose(before,after,atol=1e-5,rtol=1e-5):
            raise AssertionError(('Requested decoded features changed',scale,difference))
        received=reconstructed.clone();received[0]=x[0]
        result=(received,psm,record_len,affine,req,*rest)
        if self.deadline_audit!='off' or self.delivery_trace is not None:
            from deadline_fusion import retain_agents
            result=retain_agents(result,keep)
        return result

    def close(self):
        for handle in self.handles:handle.remove()
        if hasattr(self.session,'close'):self.session.close()
