"""Periodic source/deadline clock over the existing causal message network.

Logical time only. Detector/encoder wall time is not modeled. This driver never
drains the network past the final detection deadline.
"""
import math


class FrameClock:
    def __init__(self, network, *, period_ms, deadline_ms):
        if not math.isfinite(period_ms) or period_ms <= 0:
            raise ValueError('period_ms must be positive and finite')
        if not math.isfinite(deadline_ms) or deadline_ms < 0:
            raise ValueError('deadline_ms must be nonnegative and finite')
        self.network = network
        self.period_ms = float(period_ms)
        self.deadline_ms = float(deadline_ms)
        self.events = []
        self._started = False

    def run(self, frames, *, on_generate, on_deadline):
        if self._started:
            raise RuntimeError('Create a new clock for a new run')
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
            raise ValueError('frames must be a positive integer')
        if not callable(on_generate) or not callable(on_deadline):
            raise ValueError('Explicit source and detector callbacks required')
        self._started = True
        start = self.network.now_ms
        actions = []
        for frame in range(frames):
            generated = start + frame * self.period_ms
            actions.append((generated, 0, frame, 'generate'))
            actions.append((generated + self.deadline_ms, 1, frame, 'deadline'))
        for time_ms, _, frame, kind in sorted(actions):
            # Completions at the boundary count as on-time. Source generation
            # precedes detection at an equal timestamp, and its zero-duration
            # control chain is processed before the detector sees its inputs.
            self.network.advance_to(time_ms)
            callback = on_generate if kind == 'generate' else on_deadline
            callback(frame, time_ms)
            if self.network.now_ms != time_ms:
                raise RuntimeError('Callbacks must not advance logical time')
            self.network.advance_to(time_ms)
            self.events.append(dict(frame=frame, kind=kind, time_ms=time_ms))
        return dict(frames=frames, period_ms=self.period_ms,
                    deadline_ms=self.deadline_ms, stopped_ms=self.network.now_ms,
                    network=self.network.summary())
