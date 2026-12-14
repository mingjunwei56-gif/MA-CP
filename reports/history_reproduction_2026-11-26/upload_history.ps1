$ErrorActionPreference = 'Stop'
$bundle = Join-Path $PSScriptRoot 'history_paired_reproduction_2026-11-26.tar.gz'
$remoteDir = '/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/reproductions/history_20261126'

if (-not (Test-Path -LiteralPath $bundle)) { throw "LOCAL_FILE_NOT_FOUND: $bundle" }
Write-Host '[1/2] Creating remote directory. Enter SSH password when prompted.'
& ssh -p 8022 weimingjun@10.11.111.17 "mkdir -p '$remoteDir'"
if ($LASTEXITCODE -ne 0) { throw 'REMOTE_DIRECTORY_FAILED' }
Write-Host '[2/2] Uploading archive. Enter SSH password when prompted.'
& scp -P 8022 $bundle "weimingjun@10.11.111.17:$remoteDir/"
if ($LASTEXITCODE -ne 0) { throw 'UPLOAD_FAILED' }
Write-Host 'UPLOAD_OK'
