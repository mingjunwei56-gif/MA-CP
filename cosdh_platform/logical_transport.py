"""Receiver-grid abstraction AFTER decode/warp/selection, BEFORE MaxFusion.

Not a sender-side compressed protocol. Costs use decoded FP32 vectors + uint32
position indices and a 32-byte logical header. Late boxes/demand remain ideal.
"""
import math
import torch


class LogicalTransport:
    def __init__(self,model,rate_mbps=math.inf,period_ms=100,deadline_ms=100):
        assert rate_mbps>0 and period_ms>0 and deadline_ms>=0
        self.rate=rate_mbps;self.period=period_ms;self.budget=deadline_ms
        self.enabled=True
        self.scene=None;self.available=0.0;self.generated=0.0;self.frame=None
        self.events=[];self.handles=[]
        for scale,fusion in enumerate(model.fusion_net):
            assert fusion.fuse_modules.__class__.__name__=='MaxFusion'
            def hook(module,inputs,kwargs,scale=scale):
                return self.before_max(inputs,kwargs,scale)
            self.handles.append(fusion.fuse_modules.register_forward_pre_hook(hook,with_kwargs=True))

    def begin_frame(self,index,scene,local_frame):
        if scene!=self.scene:
            self.available=0.0;self.scene=scene
        self.generated=local_frame*self.period;self.frame=index

    def before_max(self,inputs,kwargs,scale):
        if not self.enabled:return
        assert self.frame is not None
        features,record_len,*rest=inputs
        assert len(record_len)==1 and int(record_len[0])==features.shape[0]
        assert kwargs.get('use_warp_feature',True) is False
        assert features.dtype==torch.float32
        received=features.clone()
        c=features.shape[1]
        for slot in range(1,features.shape[0]):
            positions=int(torch.any(features[slot]!=0,dim=0).sum().item())
            size=32+positions*(4+c*4)
            start=max(self.available,self.generated)
            deadline=self.generated+self.budget
            if start>deadline:
                status='expired_before_send';end=None;on_time=False
            else:
                end=start+size*8/(self.rate*1000)
                self.available=end
                on_time=end<=deadline
                status='received_on_time' if on_time else 'received_late'
            if not on_time:received[slot]=0
            self.events.append(dict(frame=self.frame,scenario_index=self.scene,
                                    scale=scale,agent_slot=slot,nonzero_positions=positions,
                                    bytes=size,generated_ms=self.generated,deadline_ms=deadline,
                                    queue_wait_ms=start-self.generated,tx_end_ms=end,status=status))
        if math.isinf(self.rate):assert torch.equal(received,features)
        return (received,record_len,*rest),kwargs

    def close(self):
        for handle in self.handles:handle.remove()
