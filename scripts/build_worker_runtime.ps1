#Requires -Version 7.0
param(
    [string]$OutputDirectory,
    [string]$CandidateSha,
    [string]$PythonArchive,
    [string]$FFmpegDirectory,
    [string]$MSSTArchive,
    [string]$Uv = (Join-Path $env:USERPROFILE '.local/bin/uv.exe')
)
$ErrorActionPreference = 'Stop'

if (-not $OutputDirectory -and -not $env:AN_DEPLOY_ROOT) {
    throw 'Set AN_DEPLOY_ROOT or pass -OutputDirectory.'
}
if (-not $IsWindows -or
    [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'The CUDA worker runtime requires Windows x64.'
}
function Invoke-Uv {
    & $Uv --no-config @args
    if ($LASTEXITCODE -ne 0) { throw "uv exited with code $LASTEXITCODE." }
}

function Get-StringHash([string]$Text) {
    $stream = [IO.MemoryStream]::new([Text.Encoding]::UTF8.GetBytes($Text))
    try {
        (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash.ToLowerInvariant()
    } finally {
        $stream.Dispose()
    }
}

$repo = Split-Path $PSScriptRoot
$head = git -C $repo rev-parse --verify HEAD
if ($LASTEXITCODE -ne 0 -or $head -cnotmatch '^[0-9a-f]{40}$') {
    throw 'Cannot determine the full candidate Git SHA.'
}
if ($CandidateSha -and $CandidateSha -cne $head) {
    throw "The requested candidate SHA $CandidateSha differs from checkout HEAD $head."
}
$CandidateSha = $head
$source = 'workers/separation'
$hash = Get-StringHash "worker-runtime-v2`n$CandidateSha`n"
$name = 'worker-' + $hash.Substring(0, 12)
$output = if ($OutputDirectory) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
}
$parent = if ($OutputDirectory) {
    Split-Path $output
} else {
    Join-Path ($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:AN_DEPLOY_ROOT)) 'runtime'
}
if (-not $OutputDirectory) { $output = Join-Path $parent $name }
if (Test-Path -LiteralPath $output) {
    $manifestPath = Join-Path $output 'manifest.json'
    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
        $verification = $manifest.verification
        if ($manifest.runtime_sha256 -eq $hash -and $verification.candidate_sha -eq $CandidateSha -and
            $verification.msst.commit -and $verification.msst.blob_oids -and
            (Test-Path -LiteralPath (Join-Path $output 'python.exe') -PathType Leaf)) {
            $verifiedFiles = @{
                'requirements-win-x64.lock' = $verification.dependency_lock.sha256
                'bin/ffmpeg.exe' = $verification.ffmpeg.executables.'bin/ffmpeg.exe'
                'bin/ffprobe.exe' = $verification.ffmpeg.executables.'bin/ffprobe.exe'
            }
            foreach ($relative in $verifiedFiles.Keys) {
                $file = Join-Path $output $relative
                if (-not (Test-Path -LiteralPath $file -PathType Leaf) -or
                    (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $verifiedFiles[$relative]) {
                    throw "The existing worker file differs from the verification record: $relative"
                }
            }
            Write-Output $output
            return
        }
    }
    throw "The destination already exists with different or incomplete content: $output"
}
if (-not $PythonArchive -or -not $FFmpegDirectory) {
    throw 'Pass -PythonArchive and -FFmpegDirectory for the packages listed in workers/separation/an_separation/runtime_pins.json.'
}
New-Item -ItemType Directory -Force -Path $parent | Out-Null
$stage = Join-Path $parent ('.worker-build-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null

try {
    $archive = Join-Path $stage 'worker-source.zip'
    & git -C $repo archive --format=zip "--output=$archive" $CandidateSha -- $source
    if ($LASTEXITCODE -ne 0) { throw "Cannot archive the worker at $CandidateSha." }
    Expand-Archive -LiteralPath $archive -DestinationPath $stage
    $project = Join-Path $stage $source

    $pins = Get-Content -LiteralPath (Join-Path $project 'an_separation/runtime_pins.json') -Raw | ConvertFrom-Json
    $pythonVersion = $pins.python.version
    $pythonTar = Join-Path $stage 'cpython.tar.gz'
    Copy-Item -LiteralPath $PythonArchive -Destination $pythonTar
    $pythonHash = (Get-FileHash -LiteralPath $pythonTar -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($pythonHash -cne $pins.python.sha256) {
        throw "Refusing Python archive: SHA-256 mismatch. Expected $($pins.python.sha256) from $($pins.python.source); got $pythonHash."
    }
    & (Join-Path $env:SystemRoot 'System32/tar.exe') -xf $pythonTar -C $stage
    if ($LASTEXITCODE -ne 0) { throw 'Cannot extract the pinned Python archive.' }
    $runtime = Join-Path $stage 'python'
    $python = Join-Path $runtime 'python.exe'
    $packages = Join-Path $runtime 'Lib/site-packages'
    $lock = Join-Path $runtime 'requirements-win-x64.lock'
    Copy-Item -LiteralPath (Join-Path $project 'requirements-win-x64.lock') -Destination $lock
    $index = 'https://pypi.org/simple'
    Invoke-Uv pip install --python $python --target $packages --link-mode copy --no-deps --reinstall `
        --default-index $index --only-binary ':all:' --require-hashes --requirement $lock | Out-Host

    $inputArgs = @('--project', $project, '--runtime', $runtime, '--ffmpeg-directory', $FFmpegDirectory,
        '--candidate-sha', $CandidateSha, '--existing-msst', (Join-Path $repo "$source/vendor/msst/models"))
    if ($MSSTArchive) { $inputArgs += @('--msst-archive', $MSSTArchive) }
    $record = & $python -E -s -B (Join-Path $project 'scripts/verify_build_inputs.py') @inputArgs
    if ($LASTEXITCODE -ne 0) { throw 'The worker build input verification failed.' }
    $verification = $record | ConvertFrom-Json -AsHashtable
    # The build backend was installed from the hash lock above.
    Invoke-Uv pip install --python $python --target $packages --link-mode copy --no-deps `
        --no-build-isolation $project | Out-Host
    Invoke-Uv pip check --python $python | Out-Host

    # Run outside the source tree and suppress user site packages and PYTHONPATH.
    $version = & $python -I -B -m an_separation --version
    if ($LASTEXITCODE -ne 0) { throw 'The extraction worker version check failed.' }
    $imports = & $python -I -B -c 'import numpy, scipy.signal, torch, torchaudio; print(numpy.__version__, scipy.__version__, torch.__version__, torchaudio.__version__); assert torch.__version__ == "2.9.1+cu128"; assert torchaudio.__version__ == "2.9.1+cu128"'
    if ($LASTEXITCODE -ne 0) { throw 'The extraction worker import check failed.' }

    $files = [ordered]@{}
    foreach ($file in (Get-ChildItem -LiteralPath $runtime -File -Recurse -Force | Sort-Object FullName)) {
        $relative = [IO.Path]::GetRelativePath($runtime, $file.FullName).Replace('\', '/')
        $files[$relative] = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    [ordered]@{
        name = $name
        runtime_sha256 = $hash
        python = $pythonVersion
        verification = $verification
        checks = @{ worker_version = ($version -join "`n"); imports = ($imports -join "`n") }
        sha256 = $files
    } | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $runtime 'manifest.json') -Encoding utf8
    [IO.Directory]::Move($runtime, $output)
    Write-Output $output
} finally {
    # This is the unique staging directory created directly under the resolved output parent.
    Remove-Item -LiteralPath $stage -Recurse -Force
}
