"""Analytic bandwidth/power consistency audit; no new channel outcomes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

SOURCE='https://cttc-lena.gitlab.io/nr/html/classns3_1_1_nr_spectrum_value_helper.html'

def allocation(full_hz,prbs,scs_hz,mode):
    if not all(math.isfinite(x) and x>0 for x in (full_hz,prbs,scs_hz)) or int(prbs)!=prbs:
        raise ValueError('Positive finite bandwidth/SCS and integer PRBs required')
    used=12*prbs*scs_hz
    if used>full_hz:raise ValueError('Allocated bandwidth exceeds reference bandwidth')
    shift=10*math.log10(used/full_hz)
    if mode=='constant_reference_psd':power=shift
    elif mode=='full_power_on_allocated_band':power=0.
    else:raise ValueError('Explicit power allocation required')
    return dict(allocated_bandwidth_hz=used,allocated_power_change_db=power,
        allocated_noise_change_db=shift,snr_change_db=power-shift)

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile-json',type=Path,required=True)
    p.add_argument('--resources-result',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    o=p.parse_args();profile=json.loads(o.profile_json.read_text(encoding='utf8'))
    resource=json.loads(o.resources_result.read_text(encoding='utf8'))
    full=profile['bandwidth_mhz']['value']*1e6;power=profile['tx_power_dbm']['value']
    prbs=resource['resource_profile']['inputs']['allocated_prbs'];cases=[]
    # Explicit examples only: existing C7 does not specify subcarrier spacing.
    for scs in (15000,30000):
        for mode in ('constant_reference_psd','full_power_on_allocated_band'):
            case=allocation(full,prbs,scs,mode)
            cases.append(dict(scs_hz=scs,scs_basis='illustrative arithmetic, not selected numerology',mode=mode,
                              allocated_tx_dbm=power+case['allocated_power_change_db'],**case))
    result=dict(schema='bandwidth-power-consistency-v1',reference_bandwidth_hz=full,reference_tx_dbm=power,
        allocated_prbs=prbs,cases=cases,
        findings=['C7 lacks SCS/numerology and explicit occupied grid/power policy; cannot uniquely infer per-RB SINR.',
        'For constant reference PSD, signal and noise scale by the same bandwidth fraction; C3 SNR is unchanged under flat noise-only assumptions.',
        'Using all 23dBm on the narrower allocation changes the power assumption; SNR rises by 10log10(Breference/Ballocated).',
        '20MHz nominal channel is not automatically occupied RB bandwidth; guard bands/grid and power control remain unspecified.',
        'Scalar C11 SNR is conditional proxy, not proven numerically wrong solely because allocation has 10 PRBs.'],
        sources=[dict(url=SOURCE,accessed='2026-11-23',basis='Documents separate full-bandwidth and active-RB uniform power allocation modes; not a mandatory PC5 power rule.'),
        dict(url='https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/16.02.00_60/ts_138211v160200p.pdf',basis='Resource block contains twelve subcarriers; configured SCS required for frequency width.')],
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (o.profile_json,o.resources_result)},
        scope='Analytic accounting only; no selected device/SCS/power-control policy, channel trial, SINR correction, AP or previous-result overwrite. No SCI/DMRS boosting or interference. Examples are not deployment recommendations.')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    for c in cases:print('SCS_kHz:',c['scs_hz']/1000,'mode:',c['mode'],'allocated_MHz:',c['allocated_bandwidth_hz']/1e6,'tx_dBm:',round(c['allocated_tx_dbm'],4),'SNR_change_dB:',round(c['snr_change_db'],4))
    print('POWER_SCOPE_AUDIT_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
