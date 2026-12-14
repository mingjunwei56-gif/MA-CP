"""An isolated read-only evaluation wrapper around the trained joint codec."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'joint_sender_v1'))
from joint_codec import JointCodec
from spatial_error import warp_summary


class SummaryErrorCodec(JointCodec):
    def __init__(self, config, settings, bounds):
        super().__init__(config, settings, 'separate')
        self.bounds = tuple(bounds)
        self.error = dict(dx_m=0., dy_m=0., yaw_deg=0.)
        self.intervention_enabled = True
        self.summary_audit = []

    def receiver_feedback(self, receiver, ledger):
        # Original summary network, quantizer, payload and checksum roundtrip.
        received = super().receiver_feedback(receiver, ledger)
        self.summary_audit = []
        if not self.intervention_enabled:
            return received
        output = []
        for scale, value in enumerate(received):
            warped, audit = warp_summary(value, self.bounds, self.error)
            self.summary_audit.append(dict(scale=scale, shape=list(value.shape), **audit))
            output.append(warped)
        return output
