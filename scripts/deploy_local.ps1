# Installs the release build into a versioned folder and points the Start menu shortcut at it.
# Earlier versions stay in place, so rollback is: deploy_local.ps1 -Rollback <version>.
# The deployment root comes from AN_DEPLOY_ROOT; the repository holds no machine paths.
param(
    [string]$Rollback,
    [string]$WorkerRuntime,
    [string]$ModelsFrom
)
$ErrorActionPreference = 'Stop'

$root = $env:AN_DEPLOY_ROOT
if (-not $root) { throw 'Set AN_DEPLOY_ROOT to the deployment folder.' }
$root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($root)
$releases = Join-Path $root 'releases'
$repo = Split-Path $PSScriptRoot
$product = Get-Content -LiteralPath (Join-Path $repo 'product.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$shortcutName = "$($product.displayName) (開発版).lnk"
$shortcutPath = Join-Path ([Environment]::GetFolderPath('Programs')) $shortcutName

function Set-Current([string]$version) {
    $exe = Join-Path $releases "$version\audio-next.exe"
    if (-not (Test-Path $exe)) { throw "No deployed executable for $version" }
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut($shortcutPath)
    $link.TargetPath = $exe
    $link.WorkingDirectory = Split-Path $exe
    $link.Save()
    Set-Content -Encoding utf8 (Join-Path $root 'current.txt') $version
    "current=$version"
}

if ($Rollback) {
    if ($WorkerRuntime -or $ModelsFrom) { throw 'Rollback only accepts an application version.' }
    Set-Current $Rollback
    return
}

$version = (git -C $repo rev-parse --short HEAD).Trim()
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
    $runtimeRoot = Join-Path $root 'runtime'
    $destination = Join-Path $runtimeRoot $runtimeName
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
            if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
        }
    }
}

if ($ModelsFrom) {
    $sourceModels = (Resolve-Path -LiteralPath $ModelsFrom).ProviderPath
    if (-not (Test-Path -LiteralPath $sourceModels -PathType Container)) {
        throw "The models source is not a directory: $sourceModels"
    }
    $models = [IO.Path]::GetFullPath((Join-Path $root 'models'))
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

$target = Join-Path $releases $version
New-Item -ItemType Directory -Force $target | Out-Null
Copy-Item $built (Join-Path $target 'audio-next.exe') -Force
$hash = (Get-FileHash (Join-Path $target 'audio-next.exe') -Algorithm SHA256).Hash
Set-Content -Encoding utf8 (Join-Path $target 'SHA256.txt') $hash
$previous = if (Test-Path (Join-Path $root 'current.txt')) { (Get-Content (Join-Path $root 'current.txt')).Trim() } else { '' }
if ($WorkerRuntime) {
    $pointer = Join-Path $runtimeRoot 'current.txt'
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
Set-Current $version
"previous=$previous sha256=$hash"
