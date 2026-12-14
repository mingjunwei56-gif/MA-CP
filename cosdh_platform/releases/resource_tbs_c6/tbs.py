"""Conditional PSSCH RE accounting and TS38.214 TBS quantization.
Explicit resource inputs; not autonomous resource selection or radio capacity.
"""
from bisect import bisect_left
from fractions import Fraction
import math
SMALL_TBS=[24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,208,224,240,256,272,288,304,320,336,352,368,384,408,432,456,480,504,528,552,576,608,640,672,704,736,768,808,848,888,928,984,1032,1064,1128,1160,1192,1224,1256,1288,1320,1352,1416,1480,1544,1608,1672,1736,1800,1864,1928,2024,2088,2152,2216,2280,2408,2472,2536,2600,2664,2728,2792,2856,2976,3104,3240,3368,3496,3624,3752,3824]
RATE1024=[120,157,193,251,308,379,449,526,602,679,340,378,434,490,553,616,658,438,466,517,567,616,666,719,772,822,873,910,948]
DMRS={(2,):12,(3,):18,(4,):24,(2,3):15,(2,4):18,(3,4):21,(2,3,4):18}


def quantize(info,rate):
    info=Fraction(info);rate=Fraction(rate)
    if info<=0 or not 0<rate<=1:raise ValueError('Positive info and rate in(0,1]')
    if info<=3824:
        n=max(3,int(info).bit_length()-1-6)
        prime=max(24,2**n*(info//(2**n)))
        return SMALL_TBS[bisect_left(SMALL_TBS,prime)]
    n=int(info-24).bit_length()-1-5
    scaled=(info-24)/(2**n)
    rounded=(2*scaled.numerator+scaled.denominator)//(2*scaled.denominator)
    prime=max(3840,2**n*rounded)
    count=math.ceil(Fraction(prime+24,3816)) if rate<=Fraction(1,4) else math.ceil(Fraction(prime+24,8424)) if prime>8424 else 1
    return 8*count*math.ceil(Fraction(prime+24,8*count))-24


def resource_tbs(*,allocated_prbs,sl_length_symbols,psfch_symbols,x_overhead_re_per_prb,
                 dmrs_pattern,pscch_total_re,sci2_modulation_symbols,mcs,layers):
    ints=(allocated_prbs,sl_length_symbols,psfch_symbols,x_overhead_re_per_prb,pscch_total_re,sci2_modulation_symbols,mcs,layers)
    if any(isinstance(x,bool) or not isinstance(x,int) for x in ints):raise ValueError('Integer resource counts required')
    if allocated_prbs<1 or not 7<=sl_length_symbols<=14 or psfch_symbols not in (0,3) or layers!=1:
        raise ValueError('Supported profile: positive PRBs,7..14SLsymbols,0/3PSFCH,one layer')
    if min(x_overhead_re_per_prb,pscch_total_re,sci2_modulation_symbols)<0 or not 0<=mcs<=28:raise ValueError('Invalid overhead/MCS')
    pattern=tuple(sorted(set(dmrs_pattern)))
    if pattern not in DMRS:raise ValueError('Unsupported standard DMRS pattern list')
    per_prb=12*(sl_length_symbols-2-psfch_symbols)-x_overhead_re_per_prb-DMRS[pattern]
    nre=per_prb*allocated_prbs-pscch_total_re-sci2_modulation_symbols
    if per_prb<=0 or nre<=0:raise ValueError('Overheads consume all resources')
    qm=2 if mcs<=9 else 4 if mcs<=16 else 6
    rate=Fraction(RATE1024[mcs],1024);info=nre*qm*rate*layers
    bits=quantize(info,rate)
    return dict(re_per_prb=per_prb,data_re=nre,qm=qm,rate1024=RATE1024[mcs],
                n_info_bits=float(info),tbs_bits=bits,tbs_bytes=bits//8)
