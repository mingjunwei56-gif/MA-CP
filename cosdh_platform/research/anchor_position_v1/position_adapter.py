"""Replace only proposal output for a controlled local position experiment."""
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED

import numpy as np
from positions import representatives,ground,SETTINGS

METHODS=('bev_reference','bev_supported','geometry_position')
SUFFIX={'bev_reference':'','bev_supported':':pos-ctrl','geometry_position':':pos-geom'}


class PositionAdapter:
    def __init__(self,pilot,method,output,context):
        if method not in METHODS:raise ValueError('Unknown position method')
        self.pilot,self.method,self.output,self.context=pilot,method,Path(output),context
        self.original={k:getattr(pilot,k) for k in ('extract','propose','encode_summary','decode_summary','save')}
        self.geometry=[];self.index=0;self.archive=self.log=None;self.frame_context=None;self.count=0

    @contextmanager
    def installed(self):
        try:
            for name in self.original:setattr(self.pilot,name,getattr(self,name))
            yield self
        finally:
            for name,function in self.original.items():setattr(self.pilot,name,function)
            if self.archive is not None:self.archive.close()
            if self.log is not None:self.log.close()

    def extract(self,model,batch):
        # Copy original retained local point arrays BEFORE the model executes.
        # No full point cloud, GT, clean transforms or another agent's features
        # enter proposal generation for an agent.
        data=batch['ego']['processed_lidar']
        f,n,c=(data[k].detach().cpu().numpy().copy() for k in ('voxel_features','voxel_num_points','voxel_coords'))
        ctx=self.context()
        ids=list(ctx['ids']);bounds=ctx['bounds']
        self.geometry=[representatives(f,n,c,i,model.voxel_size,bounds) for i in range(len(ids))]
        self.frame_context=ctx;self.index=0
        return self.original['extract'](model,batch)

    def propose(self,feature,bounds,*args,**kwargs):
        if self.index>=len(self.geometry):raise AssertionError('Unexpected proposal order')
        base_xy,base_desc=self.original['propose'](feature,bounds,*args,**kwargs)
        points,voxel_ids,slots=self.geometry[self.index]
        selected=ground(base_xy,base_desc,points,voxel_ids,slots)
        if self.method=='bev_reference':xy,desc=base_xy,base_desc
        elif self.method=='bev_supported':xy,desc=selected['original_xy'],selected['descriptors']
        else:xy,desc=selected['geometry_xy'],selected['descriptors']
        if self.archive is None:
            self.archive=ZipFile(self.output/'geometry_support.zip','x',compression=ZIP_STORED)
            self.log=(self.output/'geometry_support.jsonl').open('x',encoding='utf-8')
        stream=BytesIO()
        np.savez_compressed(stream,base_xy=base_xy,base_descriptors=base_desc,**selected)
        name=f'{self.count:06d}.npz';self.archive.writestr(name,stream.getvalue())
        ctx=self.frame_context
        self.log.write(json.dumps(dict(method=self.method,condition=ctx['condition'],frame=ctx['frame'],
            agent_id=str(ctx['ids'][self.index]),arrays_member=name,base_count=len(base_xy),
            supported_count=len(selected['base_indices']),output_count=len(xy),candidate_voxels=len(points)),allow_nan=False)+'\n')
        self.index+=1;self.count+=1
        return xy,desc

    def encode_summary(self,*args,**kwargs):
        return self.original['encode_summary'](*args,**dict(kwargs,feature_id=kwargs['feature_id']+SUFFIX[self.method]))

    def decode_summary(self,*args,**kwargs):
        return self.original['decode_summary'](*args,**dict(kwargs,feature_id=kwargs['feature_id']+SUFFIX[self.method]))

    def save(self,path,value):
        if Path(path).name=='provenance.json':
            value=dict(value,feature_id=value['feature_id']+SUFFIX[self.method],position_method=self.method,
                position_settings=SETTINGS,descriptor_scope='Same original BEV descriptor; only supported selection/XY differ. No resampling or training.')
        return self.original['save'](path,value)
