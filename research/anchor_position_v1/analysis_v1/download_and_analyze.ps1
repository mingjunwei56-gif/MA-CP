param(
    [string]$RunName = 'smoke_20261207_034327',
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
if ($RunName -notmatch '^smoke_\d{8}_\d{6}$') { throw 'Invalid position run name.' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$stage = Join-Path $PSScriptRoot "downloaded\$RunName\download_$stamp"
$remote = "weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_position_v1/runs/$RunName"
if ($PlanOnly) { Write-Host "Source: $remote"; Write-Host "Destination: $stage"; Write-Host 'Downloads completed small experiment; local CPU diagnosis only.'; return }
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
New-Item -ItemType Directory -Path $stage | Out-Null
Write-Host 'Downloading existing position/support/correspondence evidence. No server model or training runs.'
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 -r $remote $stage
$downloadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($downloadExit -ne 0) { throw "Download failed. Partial files retained at: $stage" }
$source = Join-Path $stage $RunName
python "$PSScriptRoot\analyze_positions.py" --input-dir $source
if ($LASTEXITCODE -ne 0) { throw "Analysis failed. Existing evidence retained at: $source" }
Write-Host "ANCHOR_POSITION_EVIDENCE_DOWNLOADED_AND_ANALYZED: $stage"
