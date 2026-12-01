#Requires -Version 7.0
param(
    [string]$OutputDirectory,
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

$source = Join-Path (Split-Path $PSScriptRoot) 'workers/separation'
# The pinned MSST model code is fetched, not tracked. Install or verify it before hashing the
# sources, so a checkout without it cannot produce a runtime that fails at inference time.
Invoke-Uv run --no-project --python 3.11 python (Join-Path $source 'scripts/fetch_vendor.py')
$output = if ($OutputDirectory) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
}
$parent = if ($OutputDirectory) {
    Split-Path $output
} else {
    Join-Path ($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:AN_DEPLOY_ROOT)) 'runtime'
}
New-Item -ItemType Directory -Force -Path $parent | Out-Null
$stage = Join-Path $parent ('.worker-build-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null

try {
    $project = Join-Path $stage 'project'
    New-Item -ItemType Directory -Path $project | Out-Null
    $sourceFiles = foreach ($item in 'pyproject.toml', 'an_separation', 'vendor') {
        Get-ChildItem -LiteralPath (Join-Path $source $item) -File -Recurse |
            Where-Object { $_.FullName -notmatch '[\\/]__pycache__[\\/]' }
    }
    $sourceHashes = foreach ($file in ($sourceFiles | Sort-Object FullName)) {
        $relative = [IO.Path]::GetRelativePath($source, $file.FullName).Replace('\', '/')
        $copy = Join-Path $project $relative
        [IO.Directory]::CreateDirectory((Split-Path $copy)) | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination $copy
        "$relative $((Get-FileHash -LiteralPath $copy -Algorithm SHA256).Hash)"
    }

    $pythonVersion = '3.11.18'
    $cuda = Join-Path $stage 'cuda.in'
    @(
        'torch @ https://download.pytorch.org/whl/cu128/torch-2.9.1%2Bcu128-cp311-cp311-win_amd64.whl'
        'torchaudio @ https://download.pytorch.org/whl/cu128/torchaudio-2.9.1%2Bcu128-cp311-cp311-win_amd64.whl'
    ) | Set-Content -LiteralPath $cuda -Encoding utf8
    $lock = Join-Path $stage 'requirements.txt'
    Invoke-Uv pip compile (Join-Path $project 'pyproject.toml') $cuda --extra inference `
        --python-version $pythonVersion --python-platform x86_64-pc-windows-msvc --no-python-downloads `
        --no-header --no-annotate --output-file $lock | Out-Null

    $requirements = Get-Content -LiteralPath $lock -Raw
    $hash = Get-StringHash ("cpython-$pythonVersion-windows-x86_64`n" +
        ($sourceHashes -join "`n") + "`n" + $requirements)
    $name = 'worker-' + $hash.Substring(0, 12)
    if (-not $OutputDirectory) { $output = Join-Path $parent $name }
    if (Test-Path -LiteralPath $output) {
        $manifestPath = Join-Path $output 'manifest.json'
        if ((Test-Path -LiteralPath $manifestPath -PathType Leaf) -and
            (Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json).runtime_sha256 -eq $hash -and
            (Test-Path -LiteralPath (Join-Path $output 'python.exe') -PathType Leaf)) {
            Write-Output $output
            return
        }
        throw "The destination already exists with different or incomplete content: $output"
    }

    $pythonInstall = Join-Path $stage 'python-install'
    Invoke-Uv python install "cpython-$pythonVersion-windows-x86_64-none" --install-dir $pythonInstall --no-bin --no-registry | Out-Host
    $runtime = Join-Path $stage 'runtime'
    Move-Item -LiteralPath (Join-Path $pythonInstall "cpython-$pythonVersion-windows-x86_64-none") -Destination $runtime
    $python = Join-Path $runtime 'python.exe'
    $packages = Join-Path $runtime 'Lib/site-packages'
    Copy-Item -LiteralPath $lock -Destination $runtime
    Invoke-Uv pip install --python $python --target $packages --link-mode copy --no-deps --requirement $lock | Out-Host
    Invoke-Uv pip install --python $python --target $packages --link-mode copy --no-deps $project | Out-Host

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
        checks = @{ worker_version = ($version -join "`n"); imports = ($imports -join "`n") }
        sha256 = $files
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $runtime 'manifest.json') -Encoding utf8
    [IO.Directory]::Move($runtime, $output)
    Write-Output $output
} finally {
    # This is the unique staging directory created directly under the resolved output parent.
    Remove-Item -LiteralPath $stage -Recurse -Force
}
