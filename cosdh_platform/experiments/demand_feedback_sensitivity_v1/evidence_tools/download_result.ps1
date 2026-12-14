param([string]$RunName = 'all_20261209_174207_239809')
$ErrorActionPreference = 'Stop'
if ($RunName -notmatch '^all_\d{8}_\d{6}_\d{6}$') { throw 'Unexpected run name.' }
$experiment = Split-Path -Parent $PSScriptRoot
$destination = Join-Path (Join-Path $experiment 'downloaded') $RunName
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$resultPath = Join-Path $destination 'result.json'
if (-not (Test-Path -LiteralPath $resultPath)) {
    $scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
    $partialPath = Join-Path $destination 'result.download.partial'
    $sourcePath = "weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/demand_feedback_sensitivity_v1/runs/$RunName/evaluate/result.json"
    & $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $sourcePath $partialPath
    if ($LASTEXITCODE -ne 0) { throw 'Download failed; see the SCP diagnostic. Existing server results were not modified.' }
    Move-Item -LiteralPath $partialPath -Destination $resultPath
} else {
    Write-Host 'Using existing downloaded result; no overwrite.'
}
python "$PSScriptRoot\review_result.py" --result $resultPath --output-dir $destination
if ($LASTEXITCODE -ne 0) { throw 'Evidence review failed; downloaded data retained for diagnosis.' }
Write-Host 'DEMAND_FEEDBACK_DOWNLOAD_AND_REVIEW_OK'
