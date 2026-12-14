"""Current ego + historical remote observations; original CoSDH processing."""
import bisect
import copy
import random
import numpy as np
import torch
from collections import OrderedDict
from torch.utils.data import Dataset


def common_indices(ends,max_age=5):
    starts=[0]+list(ends[:-1])
    return [i for start,end in zip(starts,ends) for i in range(start+max_age,end)]


class AgeDataset(Dataset):
    def __init__(self,base,delay):
        assert not base.train and not base.proj_first and delay in (0,1,2,3,5)
        assert not base.params.get('noise_setting',{}).get('add_noise',False)
        self.base=base;self.delay=delay;self.audit=[]
    def __len__(self):return len(self.base)
    def __getattr__(self,k):return getattr(self.base,k)
    def __getitem__(self,index):
        scene=bisect.bisect_right(self.base.len_record,index)
        start=0 if scene==0 else self.base.len_record[scene-1]
        assert index-self.delay>=start,'History crosses scene boundary'
        if self.delay==0:
            result=self.base[index]
            self.audit.append(dict(frame=index,history_frame=index,scene=scene,delay=0))
            return result
        current=self.base.retrieve_base_data(index)
        states=(random.getstate(),np.random.get_state(),torch.get_rng_state())
        reference=self.base.get_item_test(copy.deepcopy(current),index)
        ego=next(iter(current));assert current[ego]['ego']
        past=self.base.retrieve_base_data(index-self.delay)
        mixed=OrderedDict([(ego,copy.deepcopy(current[ego]))])
        missing=[]
        for agent in current:
            if agent==ego:continue
            if agent not in past:
                missing.append(str(agent));continue
            mixed[agent]=copy.deepcopy(past[agent]);mixed[agent]['ego']=False
        random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2])
        result=self.base.get_item_test(mixed,index)
        for k in ('object_bbx_center','object_bbx_mask','object_ids','label_dict'):
            result['ego'][k]=reference['ego'][k]
        database=self.base.scenario_database[scene]
        self.audit.append(dict(frame=index,history_frame=index-self.delay,scene=scene,delay=self.delay,
            current_key=self.base.return_timestamp_key(database,index-start),
            history_key=self.base.return_timestamp_key(database,index-start-self.delay),
            current_agents=[str(a) for a in current],historical_remote_agents=[str(a) for a in mixed if a!=ego],
            unavailable_agents=missing,processed_output_agents=[str(a) for a in result],
            ego_fusion_agents=[str(a) for a in result['ego']['cav_id_list']]))
        return result
