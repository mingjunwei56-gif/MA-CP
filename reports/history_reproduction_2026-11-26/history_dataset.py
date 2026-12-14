"""Fixed observation-age experiment. Not a network queue simulator."""
import bisect
import copy
from collections import OrderedDict
from torch.utils.data import Dataset


class HistoryDataset(Dataset):
    def __init__(self, dataset, delay):
        assert delay >= 0 and not dataset.train
        self.base = dataset
        self.delay = delay
        self.audit = []

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __getitem__(self, index):
        scene = bisect.bisect_right(self.base.len_record,index)
        start = 0 if scene == 0 else self.base.len_record[scene-1]
        local = index-start
        database = self.base.scenario_database[scene]
        current_key = self.base.return_timestamp_key(database,local)
        history_index = index-self.delay if local >= self.delay else None
        history_key = (self.base.return_timestamp_key(database,local-self.delay)
                       if history_index is not None else None)
        row = dict(frame=index,scenario_index=scene,current_key=current_key,
                   history_key=history_key,history_frame=history_index,
                   delay_frames=self.delay,warmup_ego_only=history_index is None)
        if self.delay == 0:
            result = self.base[index]
            row['candidate_agents'] = len(result)
            self.audit.append(row)
            return result
        current = self.base.retrieve_base_data(index)
        # Generate evaluation targets from CURRENT observations/annotations only.
        reference = self.base.get_item_test(copy.deepcopy(current),index)
        ego_id = next(iter(current))
        assert current[ego_id]['ego']
        mixed = OrderedDict([(ego_id,copy.deepcopy(current[ego_id]))])
        if history_index is not None:
            assert start <= history_index <= index
            past = self.base.retrieve_base_data(history_index)
            for agent in current:
                if agent == ego_id or agent not in past:
                    continue
                mixed[agent] = copy.deepcopy(past[agent])
                mixed[agent]['ego'] = False
        # The original transformation code now uses past sender pose -> current ego pose.
        result = self.base.get_item_test(mixed,index)
        for key in ['object_bbx_center','object_bbx_mask','object_ids','label_dict']:
            result['ego'][key] = reference['ego'][key]
        row['candidate_agents'] = len(mixed)
        row['processed_agents'] = len(result)
        self.audit.append(row)
        return result
