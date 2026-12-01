# Installs the release build into a versioned folder and points the Start menu shortcut at it.
# Rollback selects a retained application version: deploy_local.ps1 -Rollback <version>.
# The deployment root comes from AN_DEPLOY_ROOT; the repository holds no machine paths.
param(
    [string]$Rollback,
    [string]$WorkerRuntime,
    [string]$ModelsFrom,
    [ValidateRange(1, 1000)][int]$KeepReleases = 2
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'deploy_retention.ps1')

$root = $env:AN_DEPLOY_ROOT
if (-not $root) { throw 'Set AN_DEPLOY_ROOT to the deployment folder.' }
$root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($root)
$releases = Join-Path $root 'releases'
$runtimeRoot = Join-Path $root 'runtime'
Assert-LocalPath $releases
Assert-LocalPath $runtimeRoot
New-Item -ItemType Directory -Force -Path $root | Out-Null
$lockPath = Join-Path $root '.deploy.lock'
Assert-LocalPath $lockPath
$deploymentLock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'Write', 'None')
try {
    $repo = Split-Path $PSScriptRoot
    $product = Get-Content -LiteralPath (Join-Path $repo 'product.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $programs = [Environment]::GetFolderPath('Programs')

    function Set-Current([string]$version) {
        if ($version -cnotmatch '^[0-9a-f]{7,40}$') { throw "Invalid release version: $version" }
        $exe = Join-Path $releases "$version\audio-next.exe"
        Assert-LocalPath $exe
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "No deployed executable for $version" }
        $shell = New-Object -ComObject WScript.Shell
        foreach ($entry in @(
            @{ Name = "$($product.displayName) (開発版).lnk"; Arguments = '' }
            @{ Name = "$($product.displayName) (開発版・診断).lnk"; Arguments = '--diagnostic' }
        )) {
            $link = $shell.CreateShortcut((Join-Path $programs $entry.Name))
            $link.TargetPath = $exe
            $link.WorkingDirectory = Split-Path $exe
            $link.Arguments = $entry.Arguments
            $link.Save()
        }
        $currentPath = Join-Path $root 'current.txt'
        Assert-LocalPath $currentPath
        Set-Content -Encoding utf8 -LiteralPath $currentPath -Value $version
        "current=$version"
    }

    if ($Rollback) {
        if ($WorkerRuntime -or $ModelsFrom) { throw 'Rollback only accepts an application version.' }
        Set-Current $Rollback
        return
    }

    $version = (git -C $repo rev-parse --short=7 HEAD).Trim()
    if (git -C $repo status --porcelain) { throw 'The working tree has uncommitted changes; deploy a commit.' }
    $targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $repo 'target' }
    $built = Join-Path $targetDir 'release\audio-next.exe'
    if (-not (Test-Path $built)) { throw 'Build the release executable first.' }

    if ($WorkerRuntime) {
        $sourceRuntime = (Resolve-Path -LiteralPath $WorkerRuntime).ProviderPath
        $manifest = Get-Content -LiteralPath (Join-Path $sourceRuntime 'manifest.json') -Raw | ConvertFrom-Json
        $runtimeHash = $manifest.runtime_sha256
        if ($runtimeHash -cnotmatch '^[0-9a-f]{64}$' -or
            -not (Test-Path -LiteralPath (Join-Path $sourceRuntime 'python.exe') -PathType Leaf)) {
            throw "Invalid worker runtime: $sourceRuntime"
        }
        $runtimeName = 'worker-' + $runtimeHash.Substring(0, 12)
        $destination = Join-Path $runtimeRoot $runtimeName
        Assert-LocalPath $destination
        New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
        if (Test-Path -LiteralPath $destination) {
            $installed = Get-Content -LiteralPath (Join-Path $destination 'manifest.json') -Raw | ConvertFrom-Json
            if ($installed.runtime_sha256 -cne $runtimeHash -or
                -not (Test-Path -LiteralPath (Join-Path $destination 'python.exe') -PathType Leaf)) {
                throw "The installed worker runtime is different or incomplete: $destination"
            }
        } else {
            $staging = Join-Path ([IO.Path]::GetFullPath($runtimeRoot)) ('.worker-copy-' + [guid]::NewGuid().ToString('N'))
            try {
                Copy-Item -LiteralPath $sourceRuntime -Destination $staging -Recurse
                [IO.Directory]::Move($staging, $destination)
            } finally {
                if (Test-Path -LiteralPath $staging) { Remove-DeploymentEntry (Get-Item -LiteralPath $staging -Force) $runtimeRoot }
            }
        }
    }

    if ($ModelsFrom) {
        $sourceModels = (Resolve-Path -LiteralPath $ModelsFrom).ProviderPath
        if (-not (Test-Path -LiteralPath $sourceModels -PathType Container)) {
            throw "The models source is not a directory: $sourceModels"
        }
        $models = [IO.Path]::GetFullPath((Join-Path $root 'models'))
        Assert-LocalPath $models
        $sourceModels = [IO.Path]::GetFullPath($sourceModels).TrimEnd('\', '/')
        if ($models.StartsWith("$sourceModels\", [StringComparison]::OrdinalIgnoreCase)) {
            throw 'The deployed models directory is inside the models source.'
        }
        if ($sourceModels -ne $models) {
            & {
                $PSNativeCommandUseErrorActionPreference = $false
                robocopy $sourceModels $models /E /XJ /R:2 /W:1
            }
            if ($LASTEXITCODE -ge 8) { throw "Model copy failed with robocopy exit code $LASTEXITCODE." }
        }
    }

    if ($version -cnotmatch '^[0-9a-f]{7,40}$') { throw "Invalid build revision: $version" }
    $pointer = Join-Path $runtimeRoot 'current.txt'
    $previousWorker = Read-DeploymentMarker $pointer
    $previous = Read-DeploymentMarker (Join-Path $root 'current.txt')
    if ($previousWorker -and $previousWorker -cnotmatch '^worker-[0-9a-f]{12}$') { throw 'Invalid worker runtime pointer.' }
    if ($previous -and $previous -cnotmatch '^[0-9a-f]{7,40}$') { throw 'Invalid application release pointer.' }
    if ($previous -and $previous -ne $version -and $previousWorker) {
        $previousRelease = Join-Path $releases $previous
        $previousWorkerMarker = Join-Path $previousRelease 'worker-runtime.txt'
        Assert-LocalPath $previousWorkerMarker
        if ((Test-Path -LiteralPath $previousRelease -PathType Container) -and
            -not (Test-Path -LiteralPath $previousWorkerMarker)) {
            [IO.File]::WriteAllText($previousWorkerMarker, $previousWorker)
        }
    }
    $target = Join-Path $releases $version
    Assert-LocalPath $target
    foreach ($name in @('audio-next.exe', 'SHA256.txt', 'worker-runtime.txt')) {
        Assert-LocalPath (Join-Path $target $name)
    }
    New-Item -ItemType Directory -Force $target | Out-Null
    Copy-Item $built (Join-Path $target 'audio-next.exe') -Force
    $hash = (Get-FileHash (Join-Path $target 'audio-next.exe') -Algorithm SHA256).Hash
    Set-Content -Encoding utf8 (Join-Path $target 'SHA256.txt') $hash
    if ($WorkerRuntime) {
        $pending = Join-Path $runtimeRoot ('.current-' + [guid]::NewGuid().ToString('N'))
        try {
            [IO.File]::WriteAllText($pending, "$runtimeName`r`n")
            if ([IO.File]::Exists($pointer)) {
                [IO.File]::Replace($pending, $pointer, [NullString]::Value)
            } else {
                [IO.File]::Move($pending, $pointer)
            }
        } finally {
            [IO.File]::Delete($pending)
        }
    }
    $releaseWorker = if ($WorkerRuntime) { $runtimeName } else { $previousWorker }
    [IO.File]::WriteAllText((Join-Path $target 'worker-runtime.txt'), $releaseWorker)
    [IO.Directory]::SetLastWriteTimeUtc($target, [DateTime]::UtcNow)
    Set-Current $version
    "previous=$previous sha256=$hash"
    Remove-OldDeployment $root $version $previous $KeepReleases
} finally {
    $deploymentLock.Dispose()
}
