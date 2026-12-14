"""Remove summary ONLY from the spatial policy, without changing the wire codec."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'semantic_increment_v1'))
from increment_codec import SemanticIncrementCodec


def hide_policy_summary(module, inputs):
    feature, summary = inputs
    return feature, torch.zeros_like(summary)


class SenderOnlyPolicyCodec(SemanticIncrementCodec):
    def __init__(self, config, settings):
        super().__init__(config, settings)
        # Hooks create neither parameters nor random draws. Encoders still receive Q.
        for policy in self.policies:
            policy.register_forward_pre_hook(hide_policy_summary)
