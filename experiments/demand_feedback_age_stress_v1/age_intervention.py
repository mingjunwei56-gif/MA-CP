"""Select a history age; reuse the exact original feedback-only intervention."""
from contextlib import contextmanager
from age_support import MODE_AGES,validate_plan
from feedback_intervention import FeedbackIntervention

class AgeStressIntervention(FeedbackIntervention):
    def __init__(self,model,settings,normalize,x_to_world):
        validate_plan(settings);super().__init__(model,settings,normalize,x_to_world)
    @contextmanager
    def mode(self,name,batch,histories):
        if self.active:raise RuntimeError('Serial nonreentrant intervention required')
        settings=self.settings
        if name not in settings['modes'] or name=='ego':raise ValueError('Unknown/non-feedback mode')
        age=MODE_AGES.get(name,0);feedback=histories[age if age else 1]
        if feedback['frame']-feedback['source_frame']!=(age if age else 1):raise ValueError('History source age mismatch')
        if len({(row['frame'],row['receiver_id'],row['scene']) for row in histories.values()})!=1:raise ValueError('Mixed history identity/frame/scene')
        if any(not (row['current_pose']==feedback['current_pose']).all() for row in histories.values()):raise ValueError('Mixed current receiver pose')
        base=('feedback_joint' if age else 'feedback_pose') if name in MODE_AGES else name
        self.settings=dict(settings,feedback_age_frames=age,modes=['native_reference','zero_identity','feedback_pose','feedback_age1','feedback_joint','ego'])
        try:
            with super().mode(base,batch,feedback) as variant:
                self.metadata.update(experiment_mode=name,requested_age_saved_frames=age,pose_std=settings['feedback_pose_std'] if name in MODE_AGES else {axis:0. for axis in settings['pose_order']})
                yield variant
        finally:self.settings=settings
