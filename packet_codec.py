"""Independent application packets. Shapes are known by the receiver model."""
import struct
import numpy as np

HEADER = struct.Struct('<4s7I')


def transmit(array, rng, loss_probability=0.0, packet_limit=1200):
    assert 0 <= loss_probability <= 1
    c,h,w = array.shape
    vectors = np.ascontiguousarray(array.reshape(c,-1).T, dtype='<f2')
    assert np.isfinite(vectors).all()
    indices = np.flatnonzero(np.any(vectors != 0,axis=1)).astype('<u4')
    capacity = (packet_limit-HEADER.size)//(4+2*c)
    assert capacity > 0
    total = max(1,(len(indices)+capacity-1)//capacity)
    restored = np.zeros_like(vectors)
    expected = np.zeros_like(vectors)
    sent_bytes = received_bytes = lost = positions_received = 0
    for seq in range(total):
        idx = indices[seq*capacity:(seq+1)*capacity]
        packet = HEADER.pack(b'CF02',c,h,w,seq,total,len(idx),0)+idx.tobytes()+vectors[idx].tobytes()
        assert len(packet) <= packet_limit
        sent_bytes += len(packet)
        if rng.random() < loss_probability:
            lost += 1
            continue
        magic,rc,rh,rw,rseq,ntotal,n,_ = HEADER.unpack(packet[:HEADER.size])
        assert magic==b'CF02' and (rc,rh,rw,rseq,ntotal)==(c,h,w,seq,total)
        assert len(packet)==HEADER.size+n*(4+2*c)
        received_idx = np.frombuffer(packet,dtype='<u4',count=n,offset=HEADER.size)
        values = np.frombuffer(packet,dtype='<f2',count=n*c,offset=HEADER.size+4*n).reshape(n,c)
        restored[received_idx] = values
        expected[idx] = vectors[idx]
        received_bytes += len(packet)
        positions_received += n
    assert np.array_equal(restored,expected)
    if loss_probability == 0:
        assert np.array_equal(restored,vectors)
    return restored.T.reshape(c,h,w).copy(), dict(
        packets_sent=total,packets_lost=lost,sent_bytes=sent_bytes,
        received_bytes=received_bytes,positions_sent=len(indices),
        positions_received=positions_received)
