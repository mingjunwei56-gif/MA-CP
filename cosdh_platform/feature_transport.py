"""Feature-only transport adapter at the existing encoder output boundary."""
import struct
import numpy as np
import torch
from packet_codec import transmit


class FeatureRoundtrip:
    def __init__(self, model, loss_probability=0.0, seed=303):
        self.enabled = False
        self.is_ego = True
        self.messages = 0
        self.bytes = 0
        self.context = {}
        self.trace = []
        self.loss_probability = loss_probability
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.totals = dict(packets_sent=0,packets_lost=0,sent_bytes=0,
                           received_bytes=0,positions_sent=0,positions_received=0)
        self.handles = [model.register_forward_pre_hook(self.before_model)]
        for scale,compressor in enumerate(model.naive_compressor_list):
            def hook(module,inputs,output,scale=scale):
                return self.transport(module,inputs,output,scale)
            self.handles.append(compressor.encoder.register_forward_hook(hook))

    def before_model(self, module, inputs):
        self.is_ego = bool(inputs[0].get('_ego_flag', True))

    def transport(self, module, inputs, output, scale):
        if not self.enabled or not self.is_ego:
            return
        restored_output = output.clone()
        # Ego forward contains ego + collaborators. Non-ego late branch untouched.
        for agent in range(1, output.shape[0]):
            a = output[agent].detach().to(torch.float16).cpu().numpy()
            c,h,w = a.shape
            restored, stats = transmit(a,self.rng,self.loss_probability)
            for key,value in stats.items():
                self.totals[key] += value
            tensor = torch.from_numpy(restored).to(device=output.device,dtype=output.dtype)
            restored_output[agent] = tensor
            self.messages += 1
            self.bytes += stats['sent_bytes']
            if self.context:
                self.trace.append(dict(**self.context,scale=scale,agent_slot=agent,
                                       bytes=stats['sent_bytes'],packets=stats['packets_sent']))
        # Original compressor casts to FP16 next: same values as unmodified path.
        if self.loss_probability == 0:
            assert torch.equal(restored_output.to(torch.float16),output.to(torch.float16))
        return restored_output

    def close(self):
        for handle in self.handles:
            handle.remove()
