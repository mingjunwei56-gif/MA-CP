"""Reuse immutable complete-interface v1; replace its byte carrier only."""
from interface import CompleteInterface,WireSession
from udp_wire import UdpLedger


class CompleteUdpInterface(CompleteInterface):
    def __init__(self,model,config_digest,checkpoint_digest,datagram_bytes,safety_timeout_s):
        super().__init__(model,config_digest,checkpoint_digest)
        self.ledger=UdpLedger(datagram_bytes,safety_timeout_s)
        # Factory in CompleteInterface resolves self.ledger dynamically.
        # Bind the initial session as well; scene reset uses the same factory.
        self.session=WireSession(self.ledger)

    def close(self):
        try:super().close()
        finally:self.ledger.close()
