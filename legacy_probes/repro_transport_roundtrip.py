"""Observe real latents and test sparse serialization; no inference replacement."""
import argparse
import json
import runpy
import struct
import sys
from pathlib import Path
import numpy as np
from opencood.tools import train_utils


def independent_packet_test(array, limit=1200):
    c, h, w = array.shape
    vectors = np.ascontiguousarray(array.reshape(c, -1).T, dtype='<f2')
    indices = np.flatnonzero(np.any(vectors != 0, axis=1)).astype('<u4')
    header = struct.Struct('<4s7I')
    capacity = (limit - header.size) // (4 + 2*c)
    assert capacity > 0
    total = max(1, (len(indices)+capacity-1)//capacity)
    packets = []
    for seq in range(total):
        idx = indices[seq*capacity:(seq+1)*capacity]
        packet = (header.pack(b'CSP1', c, h, w, seq, total, len(idx), 0)
                  + idx.tobytes() + vectors[idx].tobytes())
        assert len(packet) <= limit
        packets.append(packet)
    tests = []
    for probability in (0.0, 0.1, 0.3):
        # Separate RNG: does not perturb inference randomness.
        rng = np.random.default_rng(303)
        received = np.flatnonzero(rng.random(total) >= probability)
        restored = np.zeros_like(vectors)
        expected = np.zeros_like(vectors)
        occupancy = np.zeros(h*w, dtype=bool)
        for packet_id in received:
            packet = packets[packet_id]
            magic, rc, rh, rw, seq, ntotal, count, frame = header.unpack(packet[:header.size])
            assert magic == b'CSP1' and (rc,rh,rw,seq,ntotal)==(c,h,w,packet_id,total)
            assert len(packet) == header.size + count*(4+2*c)
            idx = np.frombuffer(packet, dtype='<u4', count=count, offset=header.size)
            values = np.frombuffer(packet, dtype='<f2', count=count*c,
                                   offset=header.size+4*count).reshape(count,c)
            assert np.all(idx < h*w) and not occupancy[idx].any()
            occupancy[idx] = True
            restored[idx] = values
            original_indices = indices[packet_id*capacity:(packet_id+1)*capacity]
            expected[original_indices] = vectors[original_indices]
        assert np.array_equal(restored, expected), 'Surviving packet reconstruction failed'
        if probability == 0:
            assert np.array_equal(restored, vectors), 'Zero-loss reconstruction failed'
        tests.append(dict(requested_loss_probability=probability, packets_sent=total,
                          packets_received=len(received), packets_lost=total-len(received),
                          actual_loss_fraction=1-len(received)/total,
                          nonzero_positions_received=int(occupancy.sum()),
                          surviving_values_exact=True,
                          missing_positions_zero=True))
    return dict(packet_header_bytes=header.size, packet_payload_limit=limit,
                serialized_bytes=sum(map(len,packets)), tests=tests)


def roundtrip(array, chunk_bytes):
    # One position index plus its complete C-channel vector; little endian.
    c, h, w = array.shape
    vectors = np.ascontiguousarray(array.reshape(c, -1).T, dtype='<f2')
    assert np.isfinite(vectors).all(), 'Nonfinite latent'
    indices = np.flatnonzero(np.any(vectors != 0, axis=1)).astype('<u4')
    values = vectors[indices]
    message = (struct.pack('<4sIIII', b'CSD1', c, h, w, len(indices))
               + indices.tobytes() + values.tobytes())
    # Application payload chunks, not IP packets. No loss, duplication or delay.
    chunks = [message[i:i+chunk_bytes] for i in range(0, len(message), chunk_bytes)]
    received = b''.join(chunks)
    magic, rc, rh, rw, count = struct.unpack('<4sIIII', received[:20])
    assert magic == b'CSD1' and (rc, rh, rw) == (c, h, w)
    idx = np.frombuffer(received, dtype='<u4', count=count, offset=20)
    val = np.frombuffer(received, dtype='<f2', count=count*c, offset=20+count*4).reshape(count,c)
    restored = np.zeros((rh*rw,rc), dtype='<f2')
    restored[idx] = val
    restored = restored.T.reshape(rc,rh,rw)
    assert np.array_equal(restored, array), 'Roundtrip mismatch'
    return dict(shape=[c,h,w], dense_fp16_bytes=array.nbytes,
                nonzero_positions=count, index_bytes=count*4,
                feature_value_bytes=values.nbytes, message_header_bytes=20,
                serialized_bytes=len(message), chunks=len(chunks),
                chunk_payload_limit=chunk_bytes, exact_fp16_values=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--epoch', type=int, default=26)
    p.add_argument('--output', default='repro_logs/36_transport_roundtrip.json')
    opt = p.parse_args()
    original = train_utils.create_model
    records = []
    handles = []

    def create(cfg):
        model = original(cfg)
        def make_hook(scale):
            def hook(module, inputs, output):
                # First observed latent only: one real vehicle at each scale.
                if any(r['scale'] == scale for r in records):
                    return
                array = output[0].detach().cpu().numpy().astype('<f2')
                result = dict(scale=scale, **roundtrip(array, 1200),
                              independent_packets=independent_packet_test(array))
                records.append(result)
                print('ROUNDTRIP:', json.dumps(result), flush=True)
            return hook
        for i, compressor in enumerate(model.naive_compressor_list):
            handles.append(compressor.encoder.register_forward_hook(make_hook(i)))
        return model

    train_utils.create_model = create
    sys.argv = ['repro_comm_probe.py', '--model_dir', opt.model_dir,
                '--epoch', str(opt.epoch), '--frames', '1',
                '--output', str(Path(opt.output).with_suffix('.probe.json'))]
    try:
        runpy.run_path(str(Path(__file__).with_name('repro_comm_probe.py')), run_name='__main__')
        assert len(records) == 3
        path = Path(opt.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(scope='Serialization test on one vehicle latent per scale, BEFORE selection. Not communication bandwidth. Excludes transport headers.', records=records), indent=2), encoding='utf-8')
        print('TRANSPORT_ROUNDTRIP_OK:', path, flush=True)
    finally:
        train_utils.create_model = original
        for handle in handles:
            handle.remove()


if __name__ == '__main__':
    main()
