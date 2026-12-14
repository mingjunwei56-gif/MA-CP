$ErrorActionPreference = 'Stop'
$localRoot = $PSScriptRoot
$remoteHost = 'weimingjun@10.11.111.17'
$remoteRoot = '/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/reproductions/history_20261126'
$runTag = Get-Date -Format 'yyyyMMdd_HHmmss'
$archive = Join-Path $localRoot 'history_paired_reproduction_2026-11-26.tar.gz'
$launcher = Join-Path $localRoot 'run_server.sh'
if (!(Test-Path -LiteralPath $archive)) { throw "Missing archive: $archive" }
if (!(Test-Path -LiteralPath $launcher)) { throw "Missing launcher: $launcher" }
& ssh -p 8022 $remoteHost "mkdir -p $remoteRoot"
if ($LASTEXITCODE -ne 0) { throw 'Remote directory creation failed' }
& scp -P 8022 $archive $launcher "${remoteHost}:$remoteRoot/"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed' }
& ssh -t -p 8022 $remoteHost "bash $remoteRoot/run_server.sh $runTag"
if ($LASTEXITCODE -ne 0) { throw 'Remote suite failed; preserve remote logs' }
$download = Join-Path $localRoot "downloaded_$runTag"
New-Item -ItemType Directory -Path $download | Out-Null
& scp -P 8022 "${remoteHost}:$remoteRoot/evidence_$runTag.tar.gz" "${remoteHost}:$remoteRoot/evidence_$runTag.sha256" $download
if ($LASTEXITCODE -ne 0) { throw 'Download failed; remote evidence preserved' }
$expected = ((Get-Content -LiteralPath (Join-Path $download "evidence_$runTag.sha256") -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath (Join-Path $download "evidence_$runTag.tar.gz") -Algorithm SHA256).Hash
if ($expected -ne $actual) { throw 'Downloaded archive SHA256 mismatch' }
Write-Host "PAIRED_HISTORY_DOWNLOADED_HASH_OK $download"
