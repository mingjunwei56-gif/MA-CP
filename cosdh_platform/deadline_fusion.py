"""Remove unavailable agent slots consistently before original Where2comm.

Single ego batch only. No source edits; ego slot always retained.
"""
import torch


def retain_agents(inputs,keep):
    x,psm,record,affine,req,*rest=inputs
    n=len(x)
    if len(record)!=1 or int(record[0])!=n:raise ValueError('Single batch required')
    if not keep or keep[0]!=0 or keep!=sorted(set(keep)) or keep[-1]>=n:
        raise ValueError('Retain ego and unique ordered valid slots')
    if len(keep)==n:return inputs
    index=torch.tensor(keep,device=x.device,dtype=torch.long)
    if psm is None or len(psm)!=n:raise ValueError('Per-agent confidence maps required')
    filtered_affine=affine.index_select(1,index).index_select(2,index)
    # req[0] is the ego receiver demand. Other entries are unused for B=1,
    # but retain consistent per-agent shape when upstream supplies N entries.
    if req is not None and len(req)==n:req=req.index_select(0,index)
    return (x.index_select(0,index),psm.index_select(0,index),
            record.new_tensor([len(keep)]),filtered_affine,req,*rest)
