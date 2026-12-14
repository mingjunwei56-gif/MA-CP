"""Exact FP16 incremental transport at the existing pre-selection latent boundary."""
import numpy as np
import torch
from incremental_codec import IncrementalSession


class IncrementalTransport:
    def __init__(self,model):
        self.enabled=True;self.scene=None;self.session=IncrementalSession()
        self.frame=None;self.is_ego=False;self.ids=[];self.events=[]
        self.totals=dict(messages=0,full_messages=0,delta_messages=0,
                         data_bytes=0,ack_bytes=0,nack_bytes=0,failed_delta_bytes=0,
                         total_application_bytes=0,full_reference_bytes=0,
                         positions=0,forced_refreshes=0,bitwise_verified_messages=0)
        self.handles=[model.register_forward_pre_hook(self.before_model)]
        for scale,compressor in enumerate(model.naive_compressor_list):
            def hook(module,inputs,output,scale=scale):
                return self.transport(output,scale)
            self.handles.append(compressor.encoder.register_forward_hook(hook))

    def begin_frame(self,frame,scene):
        if self.frame is not None and frame!=self.frame+1:
            raise ValueError('Sequential evaluation required')
        if scene!=self.scene:
            self.session=IncrementalSession();self.scene=scene
        self.frame=frame

    def before_model(self,module,inputs):
        content=inputs[0]
        self.is_ego=bool(content.get('_ego_flag',True))
        self.ids=[str(agent) for agent in content['cav_id_list']]

    def transport(self,output,scale):
        if not self.enabled or not self.is_ego:return
        if self.frame is None:raise RuntimeError('Frame context not initialized')
        assert len(self.ids)==len(output), 'Actual agent IDs must match feature slots'
        result=output.clone()
        for slot in range(1,len(output)):
            source=output[slot].detach().to(torch.float16).cpu().numpy()
            key=(str(self.scene),self.ids[slot],self.ids[0],int(scale))
            restored,stats=self.session.transmit(key,source)
            assert restored.tobytes()==np.ascontiguousarray(source,dtype='<f2').tobytes()
            result[slot]=torch.from_numpy(restored).to(output.device,dtype=output.dtype)
            self.totals['messages']+=1
            self.totals[stats['mode']+'_messages']+=1
            self.totals['forced_refreshes']+=int(stats['forced_refresh'])
            self.totals['bitwise_verified_messages']+=1
            for name in ('data_bytes','ack_bytes','nack_bytes','failed_delta_bytes',
                         'total_application_bytes','full_reference_bytes','positions'):
                self.totals[name]+=stats[name]
            self.events.append(dict(frame=self.frame,scene=self.scene,sender=self.ids[slot],
                                    receiver=self.ids[0],scale=scale,**stats))
        # Original compressor performs the same FP16 conversion immediately next.
        if result.detach().to(torch.float16).cpu().numpy().tobytes()!=output.detach().to(torch.float16).cpu().numpy().tobytes():
            raise AssertionError('Encoder FP16 bit patterns changed')
        return result

    def close(self):
        for handle in self.handles:handle.remove()
