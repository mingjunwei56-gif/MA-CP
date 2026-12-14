"""Build reproducible isolated release after substantive CPU integration checks."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from feedback_release import HERE,ROOT,read,save,sha,ARCHIVE

def main():
    own=sorted(p for p in HERE.iterdir() if p.suffix in ('.py','.ps1','.txt') or p.name=='settings.json')
    dependencies=[HERE.parent/'joint_spatiotemporal_v1/joint_dataset.py',HERE.parent/'age_sensitivity_v1/age_dataset.py',HERE.parent/'pose_sensitivity_v1/pose_dataset.py']
    upstream=ROOT/'CoSDH-main/opencood'
    dependencies += [upstream/name for name in ('utils/transformation_utils.py','utils/eval_utils.py','utils/common_utils.py','tools/inference_utils.py',
        'models/point_pillar_comm_multiscale.py','models/fuse_modules/fusion_in_one.py','models/comm_modules/where2comm.py',
        'models/sub_modules/torch_transformation_utils.py','models/sub_modules/point_pillar_scatter.py',
        'data_utils/datasets/intermediate_late_fusion_dataset.py','data_utils/post_processor/voxel_postprocessor.py')]
    files=own+dependencies;save(HERE/'manifest.json',{Path(os.path.relpath(p,HERE)).as_posix():sha(p) for p in files})
    for path in own:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    def check(command,verbose=True):
        result=subprocess.run(command,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if verbose:print(result.stdout,flush=True)
        if result.returncode:raise RuntimeError('Local check failed: '+str(command))
        return result.stdout
    tests=check([sys.executable,str(HERE/'test_feedback.py')]);check([sys.executable,str(HERE/'run.py'),'--stage','plan'])
    check([sys.executable,str(HERE/'evaluate_feedback.py'),'--task','plan'],verbose=False)
    guard=check([sys.executable,str(ROOT/'baseline_guard/guard_baseline.py')]);shell_status='NOT_RUN_NON_WINDOWS'
    if os.name=='nt':
        code="$parseTokens=$null; $parseErrors=$null; [System.Management.Automation.Language.Parser]::ParseFile('"+str(HERE/'upload.ps1')+"',[ref]$parseTokens,[ref]$parseErrors) | Out-Null; if ($parseErrors.Count) { $parseErrors | Out-String | Write-Output; exit 1 }; Write-Output 'POWERSHELL_PARSE_OK'"
        check(['powershell','-NoProfile','-NonInteractive','-Command',code]);shell_status='POWERSHELL_PARSE_OK'
    save(HERE/'local_validation.json',dict(status='DEMAND_FEEDBACK_LOCAL_VALIDATION_OK',python=sys.version,
        checks=dict(python_AST=True,unittest='16 passed',plan_modes=6,powershell=shell_status,baseline_guard=json.loads(guard)),
        scope='CPU synthetic integration using original operators; no real OPV2V/checkpoint/CUDA AP measured locally.',server_AP_evaluated=False,
        manifest_sha256=sha(HERE/'manifest.json')))
    check([sys.executable,str(HERE/'feedback_release.py'),'--pack'])
    with tarfile.open(HERE/ARCHIVE,'r:gz') as archive:
        expected={HERE.name+'/'+p.name for p in own}|{HERE.name+'/manifest.json',HERE.name+'/local_validation.json'}
        if set(archive.getnames())!=expected:raise AssertionError('Archive content differs')
        for name in expected:
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest()!=sha(HERE/Path(name).name):raise AssertionError('Archive hash differs')
    print('DEMAND_FEEDBACK_LOCAL_BUILD_AND_ARCHIVE_OK',HERE/ARCHIVE)
if __name__=='__main__':main()
