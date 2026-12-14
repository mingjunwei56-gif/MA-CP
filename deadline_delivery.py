"""Application deadline gate, independent of UDP/codec and protocol cache.

Use one time domain (monotonic local clock OR logical replay clock). Receiver
calls completed() only after full reassembly and codec verification. ACK/cache
processing is independent and must not be rolled back when perception is late.
No history substitution, bandwidth/radio assumptions, or silent feature bypass.
"""
import math


class DeadlineDelivery:
    def __init__(self,parameter_source):
        if not parameter_source or not parameter_source.strip():
            raise ValueError('Timing parameter source/assumption must be explicit')
        self.parameter_source=parameter_source
        self.frames={};self.receipts={};self.decided=set();self.last_decision=-math.inf

    def register(self,frame,generated_ms,deadline_ms,expected_keys):
        if frame in self.frames:raise ValueError('Duplicate frame')
        if not all(math.isfinite(x) for x in (generated_ms,deadline_ms)) or deadline_ms<generated_ms:
            raise ValueError('Invalid generation/deadline time')
        keys=tuple(expected_keys)
        if len(set(keys))!=len(keys):raise ValueError('Duplicate expected route')
        self.frames[frame]=(generated_ms,deadline_ms,keys)

    def completed(self,frame,key,version,completed_ms,payload):
        if frame not in self.frames:raise ValueError('Unknown frame')
        generated,deadline,keys=self.frames[frame]
        if key not in keys:raise ValueError('Unexpected route')
        if not math.isfinite(completed_ms) or completed_ms<generated:raise ValueError('Invalid completion time')
        identity=(frame,key)
        if identity in self.receipts:raise ValueError('Application output already committed')
        # Payload may be an array/tensor. No sender-side original is consulted.
        self.receipts[identity]=(version,completed_ms,payload)
        return dict(frame=frame,key=key,version=version,
                    completed_ms=completed_ms,age_ms=completed_ms-generated,
                    on_time=completed_ms<=deadline,
                    frame_already_decided=frame in self.decided,
                    protocol_cache_action='retain verified transport commit; gate does not alter codec cache')

    def decide(self,frame,now_ms):
        if frame in self.decided:raise ValueError('Frame already decided')
        generated,deadline,keys=self.frames[frame]
        if not math.isfinite(now_ms) or now_ms<deadline or now_ms<self.last_decision:
            raise ValueError('Decision must occur at/after deadline in monotonic order')
        used={};audit=[]
        for key in keys:
            receipt=self.receipts.get((frame,key))
            if receipt is not None and receipt[1]<=deadline:
                version,arrival,payload=receipt;used[key]=payload
                audit.append(dict(key=key,status='used',version=version,age_ms=arrival-generated))
            else:
                # No looking at a payload from the future, and no stale cache fallback.
                audit.append(dict(key=key,status='missing_at_deadline'))
        self.decided.add(frame);self.last_decision=now_ms
        return used,audit

    def release(self,frame):
        """Release application payload references after diagnostics; codec cache is separate."""
        if frame not in self.decided:raise ValueError('Cannot release undecided frame')
        _,_,keys=self.frames[frame]
        for key in keys:self.receipts.pop((frame,key),None)
