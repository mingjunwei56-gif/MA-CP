"""Explicit complete-message timing records for an exact directed workload.

Times must share one declared time domain within each scene. A completion must
represent full verified application-message availability, not first-packet RX.
Trace binding is strict; missing, unused, version or size mismatches fail closed.
"""
import hashlib
import json
import math
from pathlib import Path


class DeliveryTrace:
    def __init__(self,path):
        raw=Path(path).read_bytes();document=json.loads(raw)
        for field in ('source','time_domain','completion_definition'):
            if not isinstance(document.get(field),str) or not document[field].strip():
                raise ValueError('Explicit trace metadata required: '+field)
        if document.get('units')!='ms':raise ValueError('Trace units must be ms')
        self.metadata={k:document[k] for k in ('source','time_domain','completion_definition','units')}
        self.sha256=hashlib.sha256(raw).hexdigest();self.rows={};self.used=set()
        for row in document['messages']:
            identity=(str(row['scene']),int(row['frame']),str(row['sender']),str(row['receiver']),int(row['scale']))
            if identity in self.rows:raise ValueError('Duplicate trace identity')
            generated=row['generated_ms'];deadline=row['deadline_ms'];completed=row['completed_ms']
            if not all(isinstance(t,(int,float)) and math.isfinite(t) for t in (generated,deadline)) or deadline<generated:
                raise ValueError('Invalid generation/deadline')
            if completed is not None and (not isinstance(completed,(int,float)) or not math.isfinite(completed) or completed<generated):
                raise ValueError('Invalid completion')
            # Exact message size/version bind timing to this encoded workload.
            if not isinstance(row['encoded_bytes'],int) or row['encoded_bytes']<=0:
                raise ValueError('Positive encoded message size required')
            if not isinstance(row['version'],int) or row['version']<0:raise ValueError('Invalid version')
            self.rows[identity]=row
        if not self.rows:raise ValueError('Empty delivery trace')

    def lookup(self,scene,frame,sender,receiver,scale,stats):
        identity=(str(scene),int(frame),str(sender),str(receiver),int(scale))
        if identity in self.used:raise ValueError('Trace event reused')
        row=self.rows[identity]
        if row['version']!=stats['version'] or row['encoded_bytes']!=stats['data_bytes']:
            raise ValueError('Trace encoded workload mismatch: '+repr(identity))
        if row['completed_ms'] is None:
            raise ValueError('Non-delivery requires causal sender/cache simulation; unsupported by this timing-only replay')
        self.used.add(identity)
        return row

    def finish(self):
        if len(self.used)!=len(self.rows):raise ValueError('Unused trace events; select exact run workload')
