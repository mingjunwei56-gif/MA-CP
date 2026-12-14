"""Empirical TX/RX pairing; absence is not automatically radio packet loss."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path


def integer(value):return int(Decimal(value))
def tx_key(row):return tuple(integer(row[k]) for k in ('seq_num','timestamp','packet_size'))
def rx_key(row):return tuple(integer(row[k]) for k in ('tx_seq_num','tx_timestamp (us)','packet_size'))


def audit(root,output):
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError(output)
    rx_path=root/'rx_rsu_tx_t1_perception.csv'
    rx=[r for r in csv.DictReader(rx_path.open()) if Decimal(r['extra'])==0]
    rkeys=[rx_key(r) for r in rx]
    if len(set(rkeys))!=len(rkeys):raise ValueError('Duplicate RX packet keys')
    candidates=[];maps={}
    for path in sorted(root.glob('tx_*.csv')):
        rows=list(csv.DictReader(path.open()));keys=[tx_key(r) for r in rows]
        if len(set(keys))!=len(keys):raise ValueError('Duplicate TX keys')
        maps[path.name]=(rows,dict(zip(keys,rows)))
        candidates.append(dict(file=path.name,tx_ids=sorted({r['tx_equipment_id'] for r in rows}),
                               exact_matches=len(set(keys)&set(rkeys))))
    eligible=[c for c in candidates if c['exact_matches']==len(rx)]
    if len(eligible)!=1:raise ValueError('No unique all-packet matching source')
    selected=eligible[0]['file'];tx,txmap=maps[selected]
    rxmap=dict(zip(rkeys,rx));lo=min(k[1] for k in rkeys);hi=max(k[1] for k in rkeys)
    inside=[r for r in tx if lo<=integer(r['timestamp'])<=hi]
    paired=[]
    for row in inside:
        key=tx_key(row);received=rxmap.get(key)
        paired.append(dict(sequence=key[0],tx_timestamp_us=key[1],packet_bytes=key[2],
                           status='matched_rx' if received else 'unmatched_tx',
                           rx_timestamp_us=integer(received['rx_timestamp (us)']) if received else '',
                           latency_ms=str((Decimal(received['rx_timestamp (us)'])-Decimal(key[1]))/1000) if received else ''))
    unmatched=[r for r in paired if r['status']=='unmatched_tx']
    streaks=[];run=0
    for r in paired:
        if r['status']=='unmatched_tx':run+=1
        elif run:streaks.append(run);run=0
    if run:streaks.append(run)
    report=dict(status='EMPIRICAL_PACKET_PAIRING_OK',rx_original_rows=len(rx),
        candidate_sources=candidates,selected_tx=selected,
        tx_logged_ids=sorted({r['tx_equipment_id'] for r in tx}),
        rx_reported_tx_ids=sorted({r['tx_equipment_id'] for r in rx}),
        identity_mapping_basis='Unique sequence + exact TX microsecond timestamp + packet size among four TX files; naming agrees. ID numeric transformation undocumented.',
        window_definition='Inclusive first-to-last RX-embedded TX timestamp; observation-conditioned interval, not verified complete capture window',
        window_start_tx_us=lo,window_end_tx_us=hi,window_span_s=(hi-lo)/1e6,
        tx_in_window=len(inside),matched_rx_in_window=len(rx),unmatched_tx_in_window=len(unmatched),
        observed_unmatched_fraction=len(unmatched)/len(inside),
        longest_unmatched_run_packets=max(streaks,default=0),
        tx_before_window=sum(integer(r['timestamp'])<lo for r in tx),
        tx_after_window=sum(integer(r['timestamp'])>hi for r in tx),
        radio_loss_fraction=None,capacity_model_ready=False,
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (rx_path,root/selected,root/'parameters.csv')},
        limitations=['Unmatched may include radio loss or incomplete logging; do not label as causal radio loss.',
                     'Boundary chosen from successful receptions; censoring/capture completeness unverified.',
                     'Clock synchronization evidence and device-ID mapping documentation still needed.',
                     'This recorded workload is not a validated service curve for arbitrary CoSDH traffic.'])
    output.mkdir(parents=True)
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    with (output/'paired_events.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sample-dir',required=True);p.add_argument('--output-dir',required=True)
    args=p.parse_args();audit(args.sample_dir,args.output_dir)
