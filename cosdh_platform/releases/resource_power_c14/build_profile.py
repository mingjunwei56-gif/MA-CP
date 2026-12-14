"""Internally consistent, explicitly simulator-specific conditional grid profile."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'releases/channel_budget_c3'))
from link_budget import K_B
SOURCE='https://cttc-lena.gitlab.io/nr/html/nr-spectrum-value-helper_8cc_source.html'

def derive(nominal_hz,scs_hz,allocated_prbs,total_dbm,nf_db,temperature):
    if not all(math.isfinite(x) for x in (nominal_hz,scs_hz,total_dbm,nf_db,temperature)):
        raise ValueError('Finite inputs required')
    if scs_hz not in (15000,30000,60000,120000) or nominal_hz<=0 or temperature<=0 or nf_db<0:
        raise ValueError('Invalid configured inputs')
    rb_hz=12*scs_hz;grid_prbs=int(nominal_hz/rb_hz)
    if not isinstance(allocated_prbs,int) or not 0<allocated_prbs<=grid_prbs:raise ValueError('Grant outside grid')
    grid_hz=grid_prbs*rb_hz;used_hz=allocated_prbs*rb_hz
    used_dbm=total_dbm+10*math.log10(allocated_prbs/grid_prbs)
    grid_noise=10*math.log10(K_B*temperature*grid_hz)+30+nf_db
    used_noise=10*math.log10(K_B*temperature*used_hz)+30+nf_db
    return dict(grid_prbs=grid_prbs,rb_bandwidth_hz=rb_hz,grid_bandwidth_hz=grid_hz,
        allocated_bandwidth_hz=used_hz,grid_reference_tx_dbm=total_dbm,
        allocated_tx_dbm=used_dbm,allocated_input_noise_dbm=used_noise,
        grid_input_noise_dbm=grid_noise,
        grid_vs_nominal_snr_change_db=10*math.log10(nominal_hz/grid_hz),
        allocated_vs_grid_snr_change_db=(used_dbm-used_noise)-(total_dbm-grid_noise))

def main():
    p=argparse.ArgumentParser();p.add_argument('--radio-profile',type=Path,required=True)
    p.add_argument('--resources-result',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    o=p.parse_args();radio=json.loads(o.radio_profile.read_text(encoding='utf8'))
    resources=json.loads(o.resources_result.read_text(encoding='utf8'))
    inputs=dict(nominal_hz=radio['bandwidth_mhz']['value']*1e6,scs_hz=30000,
        allocated_prbs=resources['resource_profile']['inputs']['allocated_prbs'],
        total_dbm=radio['tx_power_dbm']['value'],nf_db=radio['receiver_noise_figure_db']['value'],temperature=290.)
    profile=dict(schema='conditional-simulator-grid-power-v1',inputs=inputs,derived=derive(**inputs),
        policy='UNIFORM_POWER_ALLOCATION_BW',power_basis='23dBm is full simulated occupied-grid reference power; allocate 10/grid_prbs of it. No concentration of all power into grant.',
        grid_basis='Exact GetEffectiveBandwidth floor(nominal/(12*SCS)) algorithm from pinned CTTC source; NOT a TS38.101 maximum-transmission-bandwidth table or configured PC5 resource pool.',
        scs_basis='30kHz explicitly selected supported simulator numerology mu1; not inferred from dataset/device and not a mandatory V2X value.',
        source=dict(url=SOURCE,version='nr-v5.2-1-g7ae5da15',accessed='2026-11-23',functions=['GetEffectiveBandwidth','CreateTxPsdOverAllRbs']),
        inherited_radio_profile=radio,inherited_tbs_cases=resources['cases'],
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (o.radio_profile,o.resources_result)},
        scope='One frozen generic-NR simulator reference. Not standardized PC5 bandwidth compliance, hardware calibration, real power control, full sidelink scheduler, RF mask or regional authorization. 6GHz inherited evaluation carrier. C7 conditional resource/SCI assumptions retained. kTB exact290K retained instead of CTTC rounded -174dBm/Hz. No slot/throughput inference, SINR/EESM/fading/interference/SCI-error model, AP or old result modification.')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'profile.json').write_text(json.dumps(profile,indent=2),encoding='utf8')
    d=profile['derived'];print('SCS_kHz:30 grid_PRBs:',d['grid_prbs'],'grid_MHz:',d['grid_bandwidth_hz']/1e6)
    print('grant_PRBs:',inputs['allocated_prbs'],'grant_MHz:',d['allocated_bandwidth_hz']/1e6,'grant_tx_dBm:',round(d['allocated_tx_dbm'],6))
    print('grant_vs_grid_SNR_delta_dB:',round(d['allocated_vs_grid_snr_change_db'],9),'grid_vs_old_20MHz_delta_dB:',round(d['grid_vs_nominal_snr_change_db'],6))
    print('RESOURCE_POWER_PROFILE_OK',o.output_dir/'profile.json')

if __name__=='__main__':main()
