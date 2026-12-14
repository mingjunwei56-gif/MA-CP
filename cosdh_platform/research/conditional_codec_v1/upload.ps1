param([switch]$SelfTest)
$ErrorActionPreference = 'Stop'
$bundle = Join-Path $PSScriptRoot 'conditional_codec_v1_20261201.tar.gz'
if (-not (Test-Path -LiteralPath $bundle)) { throw 'Release archive missing' }
$scpExe = (Get-Command scp.exe -ErrorAction Stop).Source
$sshExe = (Get-Command ssh.exe -ErrorAction Stop).Source
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$uploadLog = Join-Path $PSScriptRoot "upload_$stamp.log"
$extractLog = Join-Path $PSScriptRoot "extract_$stamp.log"
$preflightLog = Join-Path $PSScriptRoot "preflight_$stamp.log"
$remoteArchive = "conditional_codec_v1_$stamp.tar.gz"
Write-Host "Archive: $bundle"
Write-Host "Bytes: $((Get-Item -LiteralPath $bundle).Length)"
Write-Host "Upload log: $uploadLog"
Write-Host 'Enter the server password when prompted. Upload does not start GPU evaluation.'
$probe = @'
import os, pathlib, shutil, tempfile, subprocess
root = pathlib.Path('/data/weimingjun/Collab_Percep/CoSDH')
print('REMOTE_USER:', os.getuid(), 'TARGET:', root, flush=True)
for args in (['df','-h',str(root)], ['df','-i',str(root)], ['ls','-ld',str(root)], ['ls','-l',str(root/'conditional_codec_v1_20261201.tar.gz')]):
    subprocess.run(args, check=False)
try:
    usage = shutil.disk_usage(root)
    print('FREE_BYTES:', usage.free, flush=True)
    with tempfile.NamedTemporaryFile(prefix='.pose_upload_probe_', dir=root) as f:
        f.write(b'0' * 16384)
        f.flush()
        os.fsync(f.fileno())
    print('REMOTE_WRITE_PROBE_OK', flush=True)
except OSError as e:
    print('REMOTE_WRITE_PROBE_FAILED errno=', e.errno, 'reason=', e.strerror, flush=True)
    raise SystemExit(2)
'@
if ($SelfTest) {
    # Test the same stdin pipeline locally without connecting or running the probe.
    $testReceiver = [IO.Path]::GetTempFileName()
    try {
        [IO.File]::WriteAllText($testReceiver, "import ast,sys; source=sys.stdin.read(); ast.parse(source); assert 'REMOTE_WRITE_PROBE_OK' in source; print('STDIN_SCRIPT_TRANSFER_OK')", [Text.Encoding]::ASCII)
        $probe | & python $testReceiver
        if ($LASTEXITCODE -ne 0) { throw 'Local stdin transfer test failed' }
    } finally {
        Remove-Item -LiteralPath $testReceiver -Force
    }
    return
}
$ErrorActionPreference = 'Continue'
$probe | & $sshExe -T -o ConnectTimeout=15 -p 8022 weimingjun@10.11.111.17 python3 - 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $preflightLog
$probeExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($probeExit -ne 0) { throw "Remote preflight failed. Send diagnostics from: $preflightLog" }
# Windows PowerShell 5 can turn native stderr (including scp -v output) into
# terminating errors under Stop. Preserve those diagnostics and the real exit code.
$ErrorActionPreference = 'Continue'
& $scpExe -o ConnectTimeout=15 -o ConnectionAttempts=1 -P 8022 $bundle "weimingjun@10.11.111.17:/data/weimingjun/Collab_Percep/CoSDH/$remoteArchive" 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $uploadLog
$uploadExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($uploadExit -ne 0) {
    Write-Host "SCP exit code: $uploadExit. Last diagnostics:"
    Get-Content -LiteralPath $uploadLog -Tail 20
    throw "Upload failed. Send the last 20 lines from: $uploadLog"
}
$ErrorActionPreference = 'Continue'
& $sshExe -o ConnectTimeout=15 -p 8022 weimingjun@10.11.111.17 "cd /data/weimingjun/Collab_Percep/CoSDH && tar -xzf $remoteArchive && echo POSE_RELEASE_EXTRACTED" 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $extractLog
$extractExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($extractExit -ne 0) { throw "Remote extraction failed (exit $extractExit). See: $extractLog" }
Write-Output 'Upload and extraction completed. GPU evaluation has not started.'
