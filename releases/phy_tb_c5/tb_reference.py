"""GPL-2.0-only. Scalar adaptation of pinned CTTC NrEesmErrorModel routines.
Reference behavior, including its CRC/lifting conventions, not a standards audit.
Original CTTC/Interdigital attribution retained in sibling C4 source snapshot.
"""
from bisect import bisect_right
import json
import math
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phy_reference_c4'))
from lookup_reference import lookup
LIFT=[2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30,32,36,40,44,48,52,56,60,64,72,80,88,96,104,112,120,128,144,160,176,192,208,224,240,256,288,320,352,384]
ECR=json.loads((HERE/'reference/mcs_table1.json').read_text())['ecr']


def base_graph(bits,mcs):
    r=ECR[mcs]
    return 2 if bits<=292 or r<=.25 or (bits<=3824 and r<=.67) else 1


def segment(payload_bytes,mcs):
    if isinstance(payload_bytes,bool) or not isinstance(payload_bytes,int) or payload_bytes<1:raise ValueError('Positive integer TB payload bytes')
    if not isinstance(mcs,int) or not 0<=mcs<29:raise ValueError('Table1 MCS0..28')
    a=8*payload_bytes;bg=base_graph(a,mcs);b=a+24
    kcb=8448 if bg==1 else 3840
    kb=22 if bg==1 else (10 if b>=640 else 9 if b>=560 else 8 if b>=192 else 6)
    c=1 if b<=kcb else math.ceil(b/(kcb-24));b1=b if c==1 else b+24*c
    k1=b1//c
    # Preserve reference upper_bound(K1/Kb + .001), including strict boundary.
    idx=bisect_right(LIFT[:-1],k1/kb+.001)
    z=LIFT[idx];k=z*(22 if bg==1 else 10)
    return dict(payload_bits=a,bg=bg,tb_crc_bits=24,segmentation_input_bits=b,
                cb_count=c,lifting_size=z,cb_bits=k,lookup_bg=base_graph(k,mcs))


def decode_reference(payload_bytes,mcs,sinr_db,curves):
    detail=segment(payload_bytes,mcs)
    available=sorted([c for c in curves if c['bg']==detail['lookup_bg'] and c['mcs']==mcs],key=lambda c:c['cb_size_bits'])
    if not available:raise ValueError('No calibrated curve for reference graph/MCS')
    sizes=[c['cb_size_bits'] for c in available]
    idx=max(0,bisect_right(sizes,detail['cb_bits'])-1);curve=available[idx]
    cbler,region=lookup(curve,sinr_db)
    tbler=1-(1-cbler)**detail['cb_count']
    return dict(detail,curve_cb_bits=curve['cb_size_bits'],reference_cbler=cbler,reference_tbler=tbler,lookup_region=region)
