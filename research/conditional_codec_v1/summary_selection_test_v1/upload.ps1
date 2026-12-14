$ErrorActionPreference = 'Stop'
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
python "$PSScriptRoot\run_test.py" --task plan
if ($LASTEXITCODE -ne 0) { throw 'Local release verification failed.' }
$target = 'weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/'
Write-Host 'Uploading isolated locked-threshold test evaluator; no training/job starts during upload.'
& $scpExe -P 8022 -r "$PSScriptRoot" $target
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
Write-Host 'SUMMARY_SELECTION_TEST_UPLOAD_OK'
