"""Non-learned BEV anchor proposal and explicit, bounded application messages.

No pose, GT, global coordinates or remote arrays are used to propose anchors.
This is a registration prototype, not a proven static-landmark extractor.
"""
import json
import struct
import zlib
import numpy as np

HEADER = struct.Struct('<4sBHI')
CRC = struct.Struct('<I')
MAX_ANCHORS = 128
DESC_DIM = 16
XY_STEP = .01
MAX_META = 4096


def _array(value, columns):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != columns or not np.isfinite(array).all():
        raise ValueError('Invalid finite matrix')
    return array


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def propose(feature, lidar_range, count=MAX_ANCHORS, separation_m=2.):
    """Local grid features -> spatially separated saliency peaks + group descriptors.

    3x3 norm-weighted centroids supply sub-cell coordinates; descriptors are
    3x3 local channel means grouped into16 fixed bins and normalized. Both are
    experimental, view-dependent quantities, not learned rotation invariants.
    """
    f = np.asarray(feature, dtype=np.float64)
    bounds = np.asarray(lidar_range, dtype=np.float64)
    if f.ndim != 3 or f.shape[0] < DESC_DIM or min(f.shape[1:]) < 3 or not np.isfinite(f).all():
        raise ValueError('Finite C>=16,H>=3,W>=3 feature required')
    if bounds.shape != (6,) or not np.isfinite(bounds).all() or np.any(bounds[3:] <= bounds[:3]):
        raise ValueError('Invalid point-cloud range')
    if not 1 <= count <= MAX_ANCHORS or separation_m <= 0:
        raise ValueError('Invalid anchor proposal settings')
    channels, height, width = f.shape
    dx, dy = (bounds[3]-bounds[0])/width, (bounds[4]-bounds[1])/height
    saliency = np.linalg.norm(f, axis=0)
    saliency[[0, -1], :] = 0
    saliency[:, [0, -1]] = 0
    order = np.argsort(-saliency.ravel(), kind='stable')
    coordinates, descriptors = [], []
    # Binary exclusion avoids an O(grid_cells * anchors) distance search.
    blocked = np.zeros((height, width), dtype=bool)
    ry, rx = int(np.ceil(separation_m/dy)), int(np.ceil(separation_m/dx))
    groups = np.array_split(np.arange(channels), DESC_DIM)
    for flat in order:
        y, x = divmod(int(flat), width)
        if saliency[y, x] <= 1e-12:
            break
        if blocked[y, x]:
            continue
        patch = f[:, y-1:y+2, x-1:x+2]
        weight = np.linalg.norm(patch, axis=0)
        yy, xx = np.mgrid[y-1:y+2, x-1:x+2]
        total = weight.sum()
        px = bounds[0]+((xx*weight).sum()/total+.5)*dx
        py = bounds[1]+((yy*weight).sum()/total+.5)*dy
        desc = np.array([patch[g].mean() for g in groups])
        if np.linalg.norm(desc) <= 1e-12:
            continue
        coordinates.append((px, py))
        descriptors.append(desc)
        y0, y1 = max(0,y-ry), min(height,y+ry+1)
        x0, x1 = max(0,x-rx), min(width,x+rx+1)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        blocked[y0:y1, x0:x1] |= ((gy-y)*dy)**2+((gx-x)*dx)**2 < separation_m**2
        if len(coordinates) == count:
            break
    return np.array(coordinates, dtype=np.float64).reshape(-1,2), _unit(np.array(descriptors, dtype=np.float64).reshape(-1,DESC_DIM))


def _pack(magic, metadata, payload):
    meta = json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(meta) > MAX_META:
        raise ValueError('Oversized metadata')
    data = HEADER.pack(magic, 1, len(meta), len(payload))+meta+payload
    return data+CRC.pack(zlib.crc32(data))


def _unpack(blob, magic):
    if not isinstance(blob, bytes) or len(blob) < HEADER.size+CRC.size or len(blob) > 10000:
        raise ValueError('Invalid bounded message')
    tag, version, m, p = HEADER.unpack_from(blob)
    if tag != magic or version != 1 or m > MAX_META or len(blob) != HEADER.size+m+p+CRC.size:
        raise ValueError('Message framing differs')
    if CRC.unpack_from(blob, len(blob)-CRC.size)[0] != zlib.crc32(blob[:-CRC.size]):
        raise ValueError('CRC mismatch')
    metadata = json.loads(blob[HEADER.size:HEADER.size+m].decode('utf-8'))
    if not isinstance(metadata, dict):
        raise ValueError('Invalid metadata')
    return metadata, blob[HEADER.size+m:-CRC.size]


def encode_summary(xy, descriptors, *, receiver_id, frame, time_ms, feature_id):
    xy, desc = _array(xy, 2), _array(descriptors, DESC_DIM)
    if len(xy) != len(desc) or len(xy) > MAX_ANCHORS or not np.isfinite(time_ms) or not feature_id:
        raise ValueError('Invalid summary fields')
    quant = np.rint(xy/XY_STEP)
    if np.any(np.abs(quant) > 1000000):
        raise ValueError('Anchor coordinate out of bounds')
    payload = quant.astype('<i4').tobytes()+np.rint(np.clip(_unit(desc),-1,1)*127).astype('i1').tobytes()
    return _pack(b'AS01', dict(receiver_id=str(receiver_id), frame=int(frame), time_ms=float(time_ms),
        feature_id=str(feature_id), count=len(xy), descriptor_dim=DESC_DIM, xy_step_m=XY_STEP,
        coordinate_frame='receiver_local_at_summary_capture'), payload)


def decode_summary(blob, *, receiver_id, frame, feature_id):
    meta, payload = _unpack(blob, b'AS01')
    if meta.get('receiver_id') != str(receiver_id) or meta.get('frame') != frame or meta.get('feature_id') != feature_id:
        raise ValueError('Summary route/frame/feature mismatch')
    n = meta.get('count')
    if type(n) is not int or not 0 <= n <= MAX_ANCHORS or meta.get('descriptor_dim') != DESC_DIM or meta.get('xy_step_m') != XY_STEP:
        raise ValueError('Unsupported anchor specification')
    if meta.get('coordinate_frame') != 'receiver_local_at_summary_capture' or not np.isfinite(meta.get('time_ms', np.nan)) or len(payload) != n*(8+DESC_DIM):
        raise ValueError('Invalid summary payload')
    xy = np.frombuffer(payload[:8*n], dtype='<i4').reshape(n,2).astype(float)*XY_STEP
    desc = _unit(np.frombuffer(payload[8*n:],dtype='i1').reshape(n,DESC_DIM).astype(float)/127)
    return meta, xy, desc


def encode_correction(delta, summary_blob, *, sender_id, receiver_id, frame):
    """Small return record. Identity on fallback; metadata describes dependency."""
    import hashlib
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError('Invalid SE2 correction')
    return _pack(b'AC01', dict(sender_id=str(sender_id), receiver_id=str(receiver_id), frame=int(frame),
        summary_sha256=hashlib.sha256(summary_blob).hexdigest(), convention='left_SE2_delta_in_receiver_frame'), delta.astype('<f4').tobytes())


def decode_correction(blob, summary_blob, *, sender_id, receiver_id, frame):
    import hashlib
    meta, payload = _unpack(blob, b'AC01')
    expected = dict(sender_id=str(sender_id), receiver_id=str(receiver_id), frame=int(frame),
        summary_sha256=hashlib.sha256(summary_blob).hexdigest(), convention='left_SE2_delta_in_receiver_frame')
    if meta != expected or len(payload) != 12:
        raise ValueError('Correction dependency differs')
    delta = np.frombuffer(payload,dtype='<f4').astype(float)
    if not np.isfinite(delta).all():
        raise ValueError('Non-finite correction')
    return delta
