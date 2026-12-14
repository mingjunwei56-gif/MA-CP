"""Range-conditioned observational packet ledger, not a network capacity model."""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path


def distance(lat,lon,lat0,lon0):
    lat,lon,lat0,lon0=map(math.radians,(lat,lon,lat0,lon0))
    a=math.sin((lat-lat0)/2)**2+math.cos(lat)*math.cos(lat0)*math.sin((lon-lon0)/2)**2
    return 6371000*2*math.asin(min(1,math.sqrt(a)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evidence-root',required=True);p.add_argument('--range-m',required=True,type=float)
    p.add_argument('--max-gnss-gap-ms',required=True,type=float)
    p.add_argument('--output-dir',required=True);opt=p.parse_args()
    if opt.range_m<=0 or opt.max_gnss_gap_ms<=0:raise ValueError('Positive bounds required')
    root=Path(opt.evidence_root);out=Path(opt.output_dir)
    if out.exists():raise FileExistsError(out)
    packets=list(csv.DictReader((root/'outdoor_perception_pair_audit/paired_events.csv').open()))
    lo=int(packets[0]['tx_timestamp_us'])*1000;hi=int(packets[-1]['tx_timestamp_us'])*1000
    rsu=next(csv.DictReader((root/'outdoor_perception_context/gnss_rsu.csv').open()))
    times=[];positions=[]
    margin=int(opt.max_gnss_gap_ms*1e6)
    for row in csv.DictReader((root/'outdoor_perception_context/gnss_t1.csv').open()):
        ns=int(row['UTC_ns'])
        if lo-margin<=ns<=hi+margin:
            times.append(ns);positions.append((float(row['Latitude']),float(row['Longitude'])))
    if not times or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('GNSS time order invalid')
    selected=[];invalid=0;segment=-1;previous_index=None
    for index,row in enumerate(packets):
        ns=int(row['tx_timestamp_us'])*1000;j=bisect.bisect_left(times,ns)
        if j<len(times) and times[j]==ns:lat,lon=positions[j];gap=0.
        elif j==0 or j==len(times):invalid+=1;continue
        else:
            gap=(times[j]-times[j-1])/1e6
            if gap>opt.max_gnss_gap_ms:invalid+=1;continue
            weight=(ns-times[j-1])/(times[j]-times[j-1])
            lat,lon=(a+weight*(b-a) for a,b in zip(positions[j-1],positions[j]))
        d=distance(lat,lon,float(rsu['Latitude']),float(rsu['Longitude']))
        if d>opt.range_m:continue
        if previous_index is None or index!=previous_index+1:segment+=1
        previous_index=index
        selected.append(dict(segment=segment,packet_index=index,**row,rsu_distance_m=d,gnss_bracket_gap_ms=gap))
    if not selected:raise ValueError('No eligible records')
    groups=[]
    for number in range(segment+1):
        rows=[r for r in selected if r['segment']==number]
        matched=[r for r in rows if r['status']=='matched_rx']
        delays=sorted(float(r['latency_ms']) for r in matched)
        groups.append(dict(segment=number,tx_records=len(rows),matched_rx=len(matched),unmatched_tx=len(rows)-len(matched),
                           start_tx_us=int(rows[0]['tx_timestamp_us']),end_tx_us=int(rows[-1]['tx_timestamp_us']),
                           span_s=(int(rows[-1]['tx_timestamp_us'])-int(rows[0]['tx_timestamp_us']))/1e6,
                           latency_median_ms=delays[len(delays)//2] if delays else None))
    count=sum(r['status']=='matched_rx' for r in selected)
    summary=dict(status='NEAR_RANGE_OBSERVATIONAL_LEDGER_OK',range_m=opt.range_m,
                 range_basis='Current CoSDH communication-range configuration, not radio coverage threshold',
                 max_gnss_gap_ms=opt.max_gnss_gap_ms,
                 interpolation_scope='Linear lat/lon between bracketing GNSS samples; gap limit is explicit analysis quality setting, not radio standard. UTC cross-device synchronization not independently calibrated.',
                 tx_records=len(selected),matched_rx=count,unmatched_tx=len(selected)-count,
                 observed_unmatched_fraction=(len(selected)-count)/len(selected),
                 invalid_gnss_brackets=invalid,segments=groups,
                 scope='Original 1000-byte/20ms recorded workload. Preserve source times and unmatched status; no iid loss fit, capacity inference, or CoSDH large-message delay assignment. Observational RX-conditioned capture window.')
    out.mkdir(parents=True)
    with (out/'packet_ledger.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
