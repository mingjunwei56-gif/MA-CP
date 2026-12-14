"""Phase1 NEW codec algorithms, no changes to upstream perception source."""
import torch
from torch import nn
from torch.nn import functional as F
from wire import quantized_roundtrip,CommunicationAccounting,pack


class ReceiverSummary(nn.Module):
    def __init__(self,channels,summary_channels,stride):
        super().__init__();self.stride=stride
        self.net=nn.Sequential(nn.Conv2d(channels,summary_channels,1),nn.Tanh())
    def forward(self,x):
        return self.net(F.avg_pool2d(x,self.stride,self.stride,ceil_mode=True))


class ConditionalEncoder(nn.Module):
    def __init__(self,channels,qchannels,hidden,latent):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels+qchannels,hidden,1),nn.ReLU(),
            nn.Conv2d(hidden,hidden//2,3,padding=1),nn.ReLU(),nn.Conv2d(hidden//2,latent,1),nn.Tanh())
    def forward(self,sender,received_summary):
        q=F.interpolate(received_summary,size=sender.shape[-2:],mode='bilinear',align_corners=False)
        return self.net(torch.cat([sender,q],1))


class IndependentEncoderBaseline(ConditionalEncoder):
    def __init__(self,channels,qchannels,hidden,latent):
        super().__init__(channels,qchannels,hidden,latent);self.qchannels=qchannels
    def forward(self,sender,received_summary=None):
        # Summary is not an argument used by the independent encoder.
        zeros=sender.new_zeros(sender.shape[0],self.qchannels,*sender.shape[-2:])
        return super().forward(sender,zeros)


class ConditionalDecoder(nn.Module):
    def __init__(self,channels,latent,hidden):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(latent+channels,hidden,3,padding=1),nn.ReLU(),
                               nn.Conv2d(hidden,channels,3,padding=1),nn.ReLU())
    def forward(self,received_latent,receiver_context):
        return self.net(torch.cat([received_latent,receiver_context],1))


class PairCodec(nn.Module):
    MODES=('independent','decoder_side','conditional')
    def __init__(self,cfg,mode):
        super().__init__()
        if mode not in self.MODES:raise ValueError(mode)
        self.cfg=cfg;self.mode=mode
        dims=cfg['channels'];qs=cfg['summary_channels'];hidden=cfg['hidden_channels']
        latents=cfg['conditional_latents'] if mode=='conditional' else cfg['independent_latents']
        self.summaries=nn.ModuleList(ReceiverSummary(c,qs,cfg['summary_stride']) for c in dims)
        Encoder=ConditionalEncoder if mode=='conditional' else IndependentEncoderBaseline
        self.encoders=nn.ModuleList(Encoder(c,qs,hidden,l) for c,l in zip(dims,latents))
        self.decoders=nn.ModuleList(ConditionalDecoder(c,l,hidden) for c,l in zip(dims,latents))
        if mode!='conditional':
            for p in self.summaries.parameters():p.requires_grad=False
        self.last_ledger=None

    def receiver_feedback(self,receiver,ledger):
        # Receiver endpoint is the only component which reads complete F_B here.
        summaries=[]
        for i,(net,fb) in enumerate(zip(self.summaries,receiver)):
            q,msg=quantized_roundtrip(net(fb),'summary',i,self.training)
            ledger.add('summary',msg);summaries.append(q)
        return summaries

    def sender_messages(self,sender,received_summaries,ledger):
        # No complete receiver feature or detection labels in this interface.
        latents=[]
        for i,(net,fa) in enumerate(zip(self.encoders,sender)):
            q=received_summaries[i] if self.mode=='conditional' else None
            z=net(fa,q)
            z,msg=quantized_roundtrip(z,'feature',i,self.training)
            ledger.add('feature',msg);latents.append(z)
        return latents

    def forward(self,sender,receiver,pose):
        if len(sender)!=len(self.encoders) or len(receiver)!=len(sender):raise ValueError('Scales')
        if any(fa.shape!=fb.shape or fa.shape[0]!=1 for fa,fb in zip(sender,receiver)):
            raise ValueError('One directed pair per batch; aligned same-shaped features required')
        ledger=CommunicationAccounting(self.cfg['total_application_budget_bytes'])
        ledger.add('pose',pack(pose.detach().cpu().numpy().astype('<f4'),'pose'))
        feedback=self.receiver_feedback(receiver,ledger) if self.mode=='conditional' else None
        z=self.sender_messages(sender,feedback,ledger)
        recon=[dec(v,fb if self.mode!='independent' else torch.zeros_like(fb))
               for dec,v,fb in zip(self.decoders,z,receiver)]
        fused=[torch.maximum(fb,r) for fb,r in zip(receiver,recon)]
        self.last_ledger=ledger.finish()
        return fused
