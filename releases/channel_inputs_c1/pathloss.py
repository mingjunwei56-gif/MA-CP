"""Conditional large-scale pathloss only, TR37.885 V15.3.0 table6.2.1-1.
Inputs: antenna separation in metres, carrier in GHz. No LOS inference or PER.
"""
import math


def pathloss_db(distance_m,frequency_ghz,*,scenario,condition):
    if not all(math.isfinite(x) and x>0 for x in (distance_m,frequency_ghz)):
        raise ValueError('Positive finite metres and GHz required')
    if scenario not in ('urban','highway'):raise ValueError('Explicit urban/highway scenario required')
    d=math.log10(distance_m);f=math.log10(frequency_ghz)
    if condition=='LOS':
        return 38.77+16.7*d+18.2*f if scenario=='urban' else 32.4+20*d+20*f
    if condition=='NLOS' and scenario=='urban':return 36.85+30*d+18.9*f
    raise ValueError('No implicit condition: NLOSv needs blockage inputs; highway NLOS unsupported here')
