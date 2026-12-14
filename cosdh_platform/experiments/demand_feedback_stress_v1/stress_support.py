"""Reuse pinned demand-v1 modules without editing or replacing their files."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
REFERENCE=HERE.parent/'demand_feedback_sensitivity_v1'
if str(REFERENCE) not in sys.path:sys.path.append(str(REFERENCE))

def profiles(settings):
    output={}
    for item in settings['profiles']:
        t=float(item['translation_std_m_each']);r=float(item['rotation_std_deg_each'])
        if t<=0 or r<=0:raise ValueError('Stress levels must be positive')
        std=dict(x=t,y=t,z=t,roll=r,yaw=r,pitch=r)
        for prefix,base in (('pose','feedback_pose'),('joint','feedback_joint')):
            output[prefix+'_'+item['tag']]=dict(base_mode=base,std=std,profile=item['tag'])
    if set(output)|{'native_reference','zero_identity','feedback_age1','ego'}!=set(settings['modes']) or len(settings['modes'])!=10:raise ValueError('Declared10-mode plan required')
    return output
