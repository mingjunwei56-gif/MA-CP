"""Only choose a larger std; all actual demand operations remain demand-v1."""
from contextlib import contextmanager
from stress_support import profiles
from feedback_intervention import FeedbackIntervention as OriginalFeedbackIntervention

ORIGINAL_MODES=['native_reference','zero_identity','feedback_pose','feedback_age1','feedback_joint','ego']

class StressIntervention(OriginalFeedbackIntervention):
    def __init__(self,model,settings,normalize,x_to_world):
        self.plan=profiles(settings);super().__init__(model,settings,normalize,x_to_world)
    @contextmanager
    def mode(self,name,batch,feedback):
        if self.active:raise RuntimeError('Serial nonreentrant intervention required')
        settings=self.settings
        if name not in settings['modes'] or name=='ego':raise ValueError('Unknown/non-feedback mode')
        declared=self.plan.get(name);base=declared['base_mode'] if declared else name
        config=dict(settings,modes=ORIGINAL_MODES)
        if declared:config['feedback_pose_std']=declared['std']
        self.settings=config
        try:
            with super().mode(base,batch,feedback) as variant:
                self.metadata.update(stress_mode=name,profile=declared['profile'] if declared else None,
                    pose_std=declared['std'] if declared else {k:0. for k in settings['pose_order']})
                yield variant
        finally:self.settings=settings
