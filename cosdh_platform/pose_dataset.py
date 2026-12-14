"""Perturb remote pose estimates only; keep voxel inputs, GT and links fixed."""
from torch.utils.data import Dataset
import numpy as np


class PoseErrorDataset(Dataset):
    def __init__(self, dataset, position_std, yaw_std, seed):
        assert not dataset.proj_first, 'Requires local-coordinate voxel inputs'
        assert position_std >= 0 and yaw_std >= 0
        self.base = dataset
        self.position_std = position_std
        self.yaw_std = yaw_std
        self.seed = seed
        self.audit = []

    def __len__(self):
        return len(self.base)

    def __getattr__(self,name):
        return getattr(self.base,name)

    def post_process(self,data_dict,output_dict):
        from collections import OrderedDict
        # Select links with clean poses; apply noisy poses only to box alignment.
        selected = OrderedDict()
        for key,content in data_dict.items():
            t = content['transformation_matrix_clean']
            distance = float((t[0,3]**2+t[1,3]**2)**0.5)
            if distance <= self.base.params['comm_range']:
                selected[key] = content
        pred,score = self.base.post_processor.post_process(
            selected,output_dict,confidence_beta=self.base.confidence_beta,
            confidence_threshold=self.base.confidence_threshold)
        gt = self.base.post_processor.generate_gt_bbx({'ego':data_dict['ego']},project_to_ego=False)
        return pred,score,gt

    def __getitem__(self,index):
        from opencood.utils.transformation_utils import x_to_world
        item = self.base[index]
        ego_id = item['ego']['cav_id_list'][0]
        estimated = {}
        for key,content in item.items():
            agent = ego_id if key == 'ego' else key
            estimated[agent] = np.array(content['lidar_poses'][0],dtype=float).copy()
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,index,2]))
        errors = {}
        for agent in sorted(estimated,key=str):
            if agent == ego_id:
                continue
            xy = rng.normal(0,self.position_std,size=2)
            yaw = float(rng.normal(0,self.yaw_std))
            estimated[agent][:2] += xy
            estimated[agent][4] += yaw
            errors[str(agent)] = dict(dx_m=float(xy[0]),dy_m=float(xy[1]),dyaw_deg=yaw)
        self.audit.append(dict(frame=index,remote_errors=errors))
        if self.position_std == 0 and self.yaw_std == 0:
            return item
        world = {agent:x_to_world(pose) for agent,pose in estimated.items()}
        ego_world = world[ego_id]
        for key,content in item.items():
            ids = content['cav_id_list']
            content['lidar_poses'] = np.array([estimated[agent] for agent in ids])
            pair = content['pairwise_t_matrix'].copy()
            for i,source in enumerate(ids):
                for j,dest in enumerate(ids):
                    pair[i,j] = np.linalg.solve(world[dest],world[source])
            content['pairwise_t_matrix'] = pair
            agent = ego_id if key == 'ego' else key
            content['transformation_matrix'] = np.linalg.solve(ego_world,world[agent])
        return item
