"""SPI1: selected spatial vectors, with an explicit bitmap or dense/empty mode."""
import struct
import zlib
import numpy as np

HEADER = struct.Struct('<4sBBH6I')  # 32B, no wireless-standard claim.
EMPTY, BITMAP, DENSE = 0, 1, 2


def pack_sparse(codes, selected, scale):
    if codes.dtype != np.uint8 or codes.ndim != 4 or codes.shape[0] != 1:
        raise ValueError('Expected [1,C,H,W] uint8 codes')
    _, channels, height, width = codes.shape
    selected = np.asarray(selected)
    if selected.shape != (1, 1, height, width) or selected.dtype != np.bool_:
        raise ValueError('Expected boolean spatial mask')
    mask = selected.reshape(-1)
    count = int(mask.sum())
    mode = EMPTY if count == 0 else DENSE if count == mask.size else BITMAP
    bitmap = np.packbits(mask, bitorder='little').tobytes() if mode == BITMAP else b''
    # One complete channel vector per selected cell, row-major spatial order.
    vectors = codes[0].reshape(channels, -1).T[mask].copy().tobytes()
    body = bitmap + vectors
    return HEADER.pack(b'SPI1', 1, scale, mode, channels, height, width,
                       count, len(bitmap), zlib.crc32(body)) + body


def unpack_sparse(message, expected_shape, scale):
    if len(message) < HEADER.size:
        raise ValueError('Truncated header')
    magic, version, actual_scale, mode, channels, height, width, count, bitmap_size, crc = HEADER.unpack_from(message)
    if (magic, version, actual_scale) != (b'SPI1', 1, scale):
        raise ValueError('Header identity')
    if (1, channels, height, width) != tuple(expected_shape) or min(channels, height, width) < 1:
        raise ValueError('Unexpected shape')
    size = height * width
    if count > size or mode not in (EMPTY, BITMAP, DENSE):
        raise ValueError('Selection count/mode')
    expected_bitmap = (size + 7) // 8 if mode == BITMAP else 0
    body = message[HEADER.size:]
    if bitmap_size != expected_bitmap or len(body) != bitmap_size + count * channels:
        raise ValueError('Body length')
    if zlib.crc32(body) != crc:
        raise ValueError('CRC')
    if mode == EMPTY:
        if count != 0:
            raise ValueError('Empty count')
        mask = np.zeros(size, dtype=bool)
    elif mode == DENSE:
        if count != size:
            raise ValueError('Dense count')
        mask = np.ones(size, dtype=bool)
    else:
        bits = np.unpackbits(np.frombuffer(body[:bitmap_size], dtype=np.uint8), bitorder='little')
        if int(bits[:size].sum()) != count or np.any(bits[size:]):
            raise ValueError('Bitmap count/padding')
        mask = bits[:size].astype(bool)
    vectors = np.frombuffer(body[bitmap_size:], dtype=np.uint8).reshape(count, channels)
    dense = np.zeros((size, channels), dtype=np.uint8)
    dense[mask] = vectors
    return dense.T.reshape(1, channels, height, width).copy(), mask.reshape(1, 1, height, width)
