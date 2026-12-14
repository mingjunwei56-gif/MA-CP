"""Resolve immutable sibling experiments without shadowing this experiment."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
REFERENCE=HERE.parent/'demand_feedback_sensitivity_v1'
STRESS=HERE.parent/'demand_feedback_stress_v1'
for folder in (REFERENCE,STRESS):
    if str(folder) not in sys.path:sys.path.append(str(folder))

MODE_AGES={'pose_age0':0,'joint_age1':1,'joint_age2':2,'joint_age3':3,'joint_age4':4}
REFERENCE_MODES={'pose_age0':'pose_t2_r5','joint_age1':'joint_t2_r5'}

def validate_plan(settings):
    if settings['modes']!=['native_reference','zero_identity',*MODE_AGES,'ego']:raise ValueError('Pinned eight-mode order required')
    if settings['history_ages']!=[1,2,3,4] or settings['common_history_margin']!=5:raise ValueError('Pinned same-scene ages1..4/common margin5 required')
    if settings['feedback_pose_std']!={'x':2.,'y':2.,'z':2.,'roll':5.,'yaw':5.,'pitch':5.}:raise ValueError('Fixed2m/5deg required')
    if settings['seed']!=303 or settings['epoch']!=26 or settings['expected_full_frames']!=2090:raise ValueError('Pinned checkpoint/seed/frame set required')
    return MODE_AGES
