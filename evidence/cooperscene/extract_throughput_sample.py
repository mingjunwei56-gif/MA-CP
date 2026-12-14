"""Bounded HTTP-range MCAP audit; raw x values have unverified units."""
import csv
import hashlib
import json
import pathlib
import statistics
import struct
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '_deps'))
import zstandard

META = json.loads((ROOT / 'scene2_mcap_schema.json').read_text(encoding='utf8'))
CHANNELS = {r['id']: r['topic'] for r in META['records'] if r['type'] == 'channel'}
CACHE = ROOT / 'range_cache'
CACHE.mkdir(exist_ok=True)


def fetch(start, end):
    path = CACHE / f'{start}-{end}.bin'
    if path.exists():
        data = path.read_bytes()
    else:
        req = urllib.request.Request(META['url'], headers={'Range': f'bytes={start}-{end}'})
        with urllib.request.urlopen(req, timeout=45) as response:
            if response.status != 206:
                raise RuntimeError('Server did not honor range request')
            data = response.read(end - start + 2)
        if len(data) != end - start + 1:
            raise RuntimeError('Incorrect range length')
        path.write_bytes(data)
    if len(data) != end - start + 1:
        raise RuntimeError('Incorrect cached range length')
    return data


def records(data, start=0):
    while start + 9 <= len(data):
        opcode, size = struct.unpack_from('<BQ', data, start)
        end = start + 9 + size
        if end > len(data):
            raise ValueError('Truncated MCAP record')
        yield opcode, data[start + 9:end]
        start = end


def vector(data):
    values = [0.0, 0.0, 0.0]
    p = 0
    while p < len(data):
        tag = data[p]
        p += 1
        field = tag >> 3
        if tag & 7 != 1 or field not in (1, 2, 3):
            raise ValueError('Unexpected Vector3 encoding')
        values[field - 1] = struct.unpack_from('<d', data, p)[0]
        p += 8
    return values


def main():
    footer = fetch(META['file_bytes'] - 37, META['file_bytes'] - 1)
    summary_start = struct.unpack_from('<Q', footer, 9)[0]
    summary = fetch(summary_start, META['file_bytes'] - 38)
    chunks = []
    for opcode, data in records(summary):
        if opcode == 8:
            begin, end, offset, length = struct.unpack_from('<QQQQ', data)
            chunks.append((offset, length, begin, end))
    chunks.sort()
    rows, provenance = [], []
    total = 0
    # Bounded audit, not a representative full-scene distribution.
    for offset, length, begin, end in chunks[:8]:
        if total + length > 90_000_000:
            break
        raw = fetch(offset, offset + length - 1)
        total += len(raw)
        opcode, size = struct.unpack_from('<BQ', raw)
        assert opcode == 6 and size + 9 == len(raw)
        data = raw[9:]
        uncompressed = struct.unpack_from('<Q', data, 16)[0]
        name_len = struct.unpack_from('<I', data, 28)[0]
        compression = data[32:32 + name_len].decode()
        p = 32 + name_len
        compressed_len = struct.unpack_from('<Q', data, p)[0]
        payload = data[p + 8:p + 8 + compressed_len]
        if compression == 'zstd':
            decoded = zstandard.ZstdDecompressor().decompress(payload, max_output_size=uncompressed)
        elif compression == '':
            decoded = payload
        else:
            raise ValueError(compression)
        assert len(decoded) == uncompressed
        for op, message in records(decoded):
            if op != 5:
                continue
            channel, sequence, log, publish = struct.unpack_from('<HIQQ', message)
            topic = CHANNELS.get(channel, '')
            if 'Throughput' not in topic:
                continue
            x, y, z = vector(message[22:])
            rows.append(dict(topic=topic, sequence=sequence, log_time_ns=log,
                             publish_time_ns=publish, x_raw=x, y_raw=y, z_raw=z))
        provenance.append(dict(offset=offset, length=length, sha256=hashlib.sha256(raw).hexdigest()))
        print(f'Chunks={len(provenance)} bytes={total} throughput_messages={len(rows)}', flush=True)
    if not rows:
        raise RuntimeError('No throughput messages found')
    rows.sort(key=lambda r: (r['log_time_ns'], r['topic']))
    with (ROOT / 'scene2_contiguous_throughput.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for topic in sorted({r['topic'] for r in rows}):
        subset = [r for r in rows if r['topic'] == topic]
        values = [r['x_raw'] for r in subset]
        intervals = [(b['log_time_ns'] - a['log_time_ns']) / 1e6 for a, b in zip(subset, subset[1:])]
        stats[topic] = dict(count=len(subset), min_raw=min(values), max_raw=max(values),
                            mean_raw=statistics.mean(values), zeros=sum(v == 0 for v in values),
                            median_interval_ms=statistics.median(intervals) if intervals else None,
                            min_interval_ms=min(intervals) if intervals else None,
                            max_interval_ms=max(intervals) if intervals else None)
    result = dict(source=META['url'], sample_scope='First up to 8 contiguous chunks, 90 MB cap',
                  chunk_bytes=total, messages=len(rows),
                  span_ms=(rows[-1]['log_time_ns'] - rows[0]['log_time_ns']) / 1e6,
                  raw_units='UNVERIFIED; do not treat as capacity',
                  zero_semantics='UNVERIFIED', chunks=provenance, topics=stats)
    (ROOT / 'scene2_contiguous_audit.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
