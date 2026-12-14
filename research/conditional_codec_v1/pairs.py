"""Deterministic nearest clean-pose pair; no GT-dependent partner selection."""
import math
from collections import OrderedDict
from torch.utils.data import Dataset


def nearest_pair(raw,comm_range):
    ego=next(iter(raw))
    if not raw[ego]['ego']:raise ValueError('First agent must be receiver')
    p=raw[ego]['params']['lidar_pose'];candidates=[]
    for k,v in raw.items():
        if k==ego:continue
        q=v['params']['lidar_pose'];d=math.hypot(q[0]-p[0],q[1]-p[1])
        if d<=comm_range:candidates.append((d,str(k),k))
    if not candidates:return None
    sender=min(candidates)[2]
    return OrderedDict([(ego,raw[ego]),(sender,raw[sender])])


class PairDataset(Dataset):
    def __init__(self,base):self.base=base;self.audit={}
    def __len__(self):return len(self.base)
    def __getattr__(self,k):return getattr(self.base,k)
    def __getitem__(self,i):
        raw=nearest_pair(self.base.retrieve_base_data(i),self.base.params['comm_range'])
        if raw is None:self.audit[i]=None;return None
        self.audit[i]=[str(k) for k in raw]
        processed=(self.base.get_item_train(raw,i) if self.base.train else self.base.get_item_test(raw,i))
        if processed['ego']['cav_num']!=2:raise AssertionError('Pair changed')
        return processed
    def collate(self,batch):
        if len(batch)!=1:raise ValueError('Batch1 for directed-pair study')
        if batch[0] is None:return None
        return self.base.collate_batch_train(batch) if self.base.train else self.base.collate_batch_test(batch)
