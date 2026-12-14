"""Audit a SEE-V2X receiver CSV without treating derived rows as receptions.

Uses only the Python standard library. Does not infer loss from sequence gaps.
"""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path


REQUIRED = ('rx_timestamp (us)', 'tx_timestamp (us)', 'latency (ms)',
            'tx_equipment_id', 'tx_seq_num', 'packet_size', 'extra')


def number(value):
    result = Decimal(value.strip())
    if not result.is_finite():
        raise ValueError('Non-finite value')
    return result


def integer(value):
    result = number(value)
    if result != result.to_integral_value():
        raise ValueError('Expected an integer')
    return int(result)


def audit(source, output, tolerance_ms=Decimal('0.001')):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if tolerance_ms < 0 or not tolerance_ms.is_finite():
        raise ValueError('Tolerance must be finite and nonnegative')
    counters = dict(rows=0, inserted_rows=0, original_rows=0, invalid_rows=0,
                    duplicate_packet_keys=0, negative_latencies=0,
                    latency_mismatches=0, tx_time_backsteps=0, rx_time_backsteps=0)
    issues, seen = [], set()
    previous = {}
    events = []
    max_error = Decimal(0)
    digest = hashlib.sha256()
    with source.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    with source.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}')
        for line, row in enumerate(reader, 2):
            counters['rows'] += 1
            try:
                extra = integer(row['extra'])
                if extra == 1:
                    counters['inserted_rows'] += 1
                    continue
                if extra != 0:
                    raise ValueError('Unknown extra flag')
                counters['original_rows'] += 1
                rx = integer(row['rx_timestamp (us)'])
                tx = integer(row['tx_timestamp (us)'])
                sender = integer(row['tx_equipment_id'])
                sequence = integer(row['tx_seq_num'])
                size = integer(row['packet_size'])
                reported = number(row['latency (ms)'])
                if min(rx, tx, sender, sequence) < 0 or size <= 0:
                    raise ValueError('Invalid packet identity, time or size')
            except (ValueError, InvalidOperation, TypeError, AttributeError) as exc:
                counters['invalid_rows'] += 1
                if len(issues) < 30:
                    issues.append(dict(line=line, error=str(exc)))
                continue
            calculated = Decimal(rx - tx) / 1000
            error = abs(calculated - reported)
            max_error = max(max_error, error)
            counters['latency_mismatches'] += int(error > tolerance_ms)
            counters['negative_latencies'] += int(calculated < 0)
            key = (sender, sequence, tx)
            duplicate = key in seen
            counters['duplicate_packet_keys'] += int(duplicate)
            seen.add(key)
            if sender in previous:
                prev_tx, prev_rx = previous[sender]
                counters['tx_time_backsteps'] += int(tx < prev_tx)
                counters['rx_time_backsteps'] += int(rx < prev_rx)
            previous[sender] = tx, rx
            events.append(dict(source_line=line, sender_id=sender, sequence=sequence,
                               tx_time_us=tx, rx_time_us=rx, packet_bytes=size,
                               reported_latency_ms=str(reported),
                               calculated_latency_ms=str(calculated),
                               duplicate_packet_key=int(duplicate)))
    if not events:
        raise ValueError('No parseable original receptions')
    problems = any(counters[k] for k in ('invalid_rows', 'duplicate_packet_keys',
                                        'negative_latencies', 'latency_mismatches'))
    report = dict(source=str(source), source_sha256=digest.hexdigest(),
                  status='needs_review' if problems else 'rx_internal_checks_passed',
                  **counters, max_latency_error_ms=str(max_error),
                  latency_check_tolerance_ms=str(tolerance_ms),
                  tolerance_scope='Numerical comparison tolerance, not a physical delay assumption',
                  rx_span_ms=str(Decimal(max(e['rx_time_us'] for e in events) -
                                         min(e['rx_time_us'] for e in events)) / 1000),
                  issues=issues, loss_fraction=None, replay_ready=False,
                  limitations=['RX-only audit cannot establish unreceived transmissions.',
                               'TX log, capture windows, session/application identity, radio configuration and clock synchronization require checks.',
                               'Inserted rows are excluded; sequence gaps are not interpreted as packet loss.',
                               'Timestamp backsteps may reflect reordering; they are reported, not automatically rejected.',
                               'Normalized events are audit data, not an executable capacity model.'])
    output.mkdir(parents=True)
    with (output / 'original_rx_events.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=events[0].keys())
        writer.writeheader()
        writer.writerows(events)
    (output / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rx-csv', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--latency-tolerance-ms', type=Decimal, default=Decimal('0.001'))
    args = parser.parse_args()
    print(json.dumps(audit(args.rx_csv, args.output_dir, args.latency_tolerance_ms), indent=2))
