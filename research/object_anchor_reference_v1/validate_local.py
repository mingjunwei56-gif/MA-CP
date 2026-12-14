import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from object_release import HERE,ROOT,verify,sha


def run(command):
    r=subprocess.run(command,cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONHASHSEED='0'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if r.returncode:raise RuntimeError(r.stdout)
    return dict(command=command,returncode=r.returncode,output=r.stdout)


def main():
    records=[run([sys.executable,'-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']),
        run([sys.executable,str(ROOT/'pc5_deployment/guard_baseline.py')]),
        run([sys.executable,str(HERE.parent/'anchor_reliability_data_v1/data_release.py')])]
    with tempfile.TemporaryDirectory(prefix='object_reference_preflight_') as tmp:
        ref=Path(tmp)/'reference';ref.mkdir();names=('observables.jsonl','labels.jsonl','observations.zip','evaluation_only.zip','feature_schema.json','plan.json','provenance.json')
        for n in names:(ref/n).write_bytes(b'synthetic CLI preflight only')
        (ref/'plan.json').write_text(json.dumps(dict(conditions=['clean','pose_mixture'],age_frames=0,official_test_sampled=False,base_frames=3,observation_passes=6)),encoding='utf-8')
        (ref/'result.json').write_text(json.dumps(dict(status='RELIABILITY_SCENE_DATA_PILOT_COMPLETED',training=False,AP_evaluated=False,official_test_sampled=False,sample_count=6,
            files_sha256={n:sha(ref/n) for n in names})),encoding='utf-8')
        records.append(run([sys.executable,str(HERE/'collect_objects.py'),'--task','plan','--reference-run',str(ref)]))
        out=Path(tmp)/'must_not_exist'
        gated=subprocess.run([sys.executable,str(HERE/'collect_objects.py'),'--task','collect','--reference-run',str(ref),'--output-dir',str(out)],
            env=dict(os.environ,PYTHONHASHSEED='0'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        if gated.returncode==0 or 'Object capture requires server CUDA; no model/output created' not in gated.stdout or out.exists():raise RuntimeError('Local CUDA gate failed: '+gated.stdout)
    script="$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(HERE/'upload.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){$e|Out-String|Write-Output;exit 1};Write-Output 'POWERSHELL_PARSE_OK'"
    records.append(run(['powershell','-NoProfile','-Command',script]))
    result=dict(status='OBJECT_ANCHOR_LOCAL_VALIDATION_OK',tests=11,records=records,source_sha256=verify(),production_plan_cli='PASS synthetic',
        upstream_decode_corner_projection_dtype_regression='PASS unchanged upstream function bodies on CPU; full CUDA/NMS pending',
        no_cuda_no_output_gate='PASS',real_model_capture=False,training=False,AP_evaluated=False)
    (HERE/'local_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(result['status'],'tests:11; upstream dtype regression passed; actual frozen detector/NMS capture pending server')


if __name__=='__main__':main()
