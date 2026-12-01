# Only deploy_local.ps1 calls the cleanup entry point after switching the current release.
function Test-ReparsePoint($item) {
    return [bool]($item.Attributes -band [IO.FileAttributes]::ReparsePoint)
}

function Assert-LocalPath([string]$path) {
    $parts = [Collections.Generic.Stack[string]]::new()
    for ($part = [IO.Path]::GetFullPath($path); $part; $part = [IO.Path]::GetDirectoryName($part)) {
        $parts.Push($part)
    }
    foreach ($part in $parts) {
        try {
            $item = Get-Item -LiteralPath $part -Force -ErrorAction Stop
        } catch [System.Management.Automation.ItemNotFoundException] {
            return
        }
        if (Test-ReparsePoint $item) { throw "Deployment path is a link: $part" }
    }
}

function Read-DeploymentMarker([string]$path) {
    Assert-LocalPath $path
    try {
        return [IO.File]::ReadAllText($path).Trim()
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
        return ''
    }
}

function Get-DeploymentProcesses {
    Get-CimInstance -ClassName Win32_Process -Property Name, ExecutablePath, CommandLine -ErrorAction Stop
}

function Get-DeploymentExecutables($item) {
    if (Test-ReparsePoint $item) { return }
    if ($item.PSIsContainer) {
        foreach ($child in Get-ChildItem -LiteralPath $item.FullName -Force) {
            Get-DeploymentExecutables $child
        }
    } elseif ($item.Extension -eq '.exe') {
        $item.Name
    }
}

function Test-DeploymentInUse($item, $processes) {
    # A link can be removed without touching the target, but a process may have
    # been launched through the link and still need it to open sibling files.
    $prefix = $item.FullName.TrimEnd('\') + '\'
    $names = @(Get-DeploymentExecutables $item)
    if (Test-ReparsePoint $item) {
        $names = @('audio-next.exe', 'python.exe', 'pythonw.exe')
    }
    foreach ($process in $processes) {
        if ($process.ExecutablePath -and $process.ExecutablePath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
        if ($process.CommandLine -and
            $process.CommandLine.Replace('/', '\').IndexOf($prefix, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
            return $true
        }
        if (-not $process.ExecutablePath -and $names -contains $process.Name) { return $true }
    }
    return $false
}

function Remove-DeploymentEntry($item, [string]$base) {
    $path = [IO.Path]::GetFullPath($item.FullName)
    $prefix = [IO.Path]::GetFullPath($base).TrimEnd('\') + '\'
    if (-not $path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Deployment entry is outside $base"
    }
    Assert-LocalPath (Split-Path -Parent $path)
    $item = Get-Item -LiteralPath $path -Force
    if (Test-ReparsePoint $item) {
        if ($item.PSIsContainer) { [IO.Directory]::Delete($path, $false) }
        else { [IO.File]::Delete($path) }
    } elseif ($item.PSIsContainer) {
        foreach ($child in Get-ChildItem -LiteralPath $path -Force) {
            Remove-DeploymentEntry $child $base
        }
        [IO.Directory]::Delete($path, $false)
    } else {
        Remove-Item -LiteralPath $path -Force
    }
}

function Read-WorkerOverride([EnvironmentVariableTarget]$scope) {
    [Environment]::GetEnvironmentVariable('AN_WORKER_PYTHON', $scope)
}

function Read-CatalogueWorker {
    $state = $env:AN_STATE_DIR
    if (-not $state) { $state = Join-Path $env:APPDATA 'local.audio-next' }
    if ($state -notmatch '^[A-Za-z]:[\\/]') { throw 'Invalid application state path' }
    $database = Join-Path $state 'catalogue.sqlite3'
    Assert-LocalPath $database
    try {
        $item = Get-Item -LiteralPath $database -Force -ErrorAction Stop
    } catch [System.Management.Automation.ItemNotFoundException] {
        return
    }
    if ($item.PSIsContainer) { throw 'Invalid catalogue file' }
    $query = @"
import json
from pathlib import Path
import sqlite3
import sys

uri = Path(sys.argv[1]).as_uri() + "?mode=ro"
with sqlite3.connect(uri, uri=True, timeout=1) as db:
    row = db.execute("SELECT value FROM setting WHERE key = 'AN_WORKER_PYTHON'").fetchone()
    value = None if row is None else row[0]
    if row is not None and not isinstance(value, str):
        raise ValueError("Invalid worker setting")
    print(json.dumps({"path": value if value and value.strip() else None}))
"@
    $value = $query | & python -I -B - $database 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $value) { throw 'Could not read catalogue worker setting' }
    (ConvertFrom-Json -InputObject $value -ErrorAction Stop).path
}

function Get-ConfiguredWorkers([string]$runtime) {
    $prefix = [IO.Path]::GetFullPath($runtime).TrimEnd('\') + '\'
    $overrides = foreach ($scope in 'Process', 'User', 'Machine') {
        try {
            Read-WorkerOverride $scope
        } catch {
            throw "Could not read AN_WORKER_PYTHON in $scope scope"
        }
    }
    try {
        $overrides = @($overrides) + @(Read-CatalogueWorker)
    } catch {
        throw 'Could not read the worker setting from the application catalogue'
    }
    foreach ($path in $overrides) {
        if (-not $path) { continue }
        if ($path -notmatch '^[A-Za-z]:[\\/]') { throw 'Configured worker path is not absolute and local' }
        $full = [IO.Path]::GetFullPath($path)
        if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Configured worker path is outside runtime'
        }
        $name = $full.Substring($prefix.Length).Split('\')[0]
        if ($name -notmatch '^worker-[0-9a-f]{12}$') { throw 'Could not identify the configured worker under runtime' }
        try {
            Assert-LocalPath $full
        } catch {
            throw 'Could not verify the configured worker path under runtime'
        }
        $name
    }
}

function Remove-OldDeployment([string]$root, [string]$current, [string]$previous, [int]$keepCount) {
    $releases = Join-Path $root 'releases'
    $runtime = Join-Path $root 'runtime'
    Assert-LocalPath $releases
    Assert-LocalPath $runtime
    $activeWorker = Read-DeploymentMarker (Join-Path $runtime 'current.txt')
    if ($activeWorker -and $activeWorker -cnotmatch '^worker-[0-9a-f]{12}$') {
        throw 'Invalid runtime/current.txt. No deployment folders were removed.'
    }
    $all = @(Get-ChildItem -LiteralPath $releases -Directory -Force |
        Where-Object Name -CMatch '^[0-9a-f]{7,40}$' |
        Sort-Object LastWriteTimeUtc -Descending)
    $keep = @($current)
    if ($keepCount -gt 1 -and $previous -ne $current -and $all.Name -contains $previous) {
        $keep += $previous
    }
    $keep += @($all | Where-Object { $keep -notcontains $_.Name } |
        Select-Object -First ([Math]::Max(0, $keepCount - $keep.Count)) |
        ForEach-Object Name)
    $retained = @($all | Where-Object { $keep -contains $_.Name })
    foreach ($item in $all | Where-Object { $keep -notcontains $_.Name }) {
        try {
            $processes = @(Get-DeploymentProcesses)
            if (Test-DeploymentInUse $item $processes) {
                Write-Warning "Keeping active release $($item.FullName)"
                $retained += $item
                continue
            }
            Remove-DeploymentEntry $item $releases
        } catch {
            Write-Warning "Keeping release $($item.FullName): $_"
            $retained += $item
        }
    }
    if (-not (Test-Path -LiteralPath $runtime)) { return }
    try {
        $workers = @($activeWorker) + @(Get-ConfiguredWorkers $runtime)
    } catch {
        Write-Warning "Keeping all worker runtimes: $_"
        return
    }
    foreach ($item in $retained) {
        if (Test-ReparsePoint $item) {
            Write-Warning "Keeping worker runtimes because a retained release is a link: $($item.FullName)"
            return
        }
        $worker = Read-DeploymentMarker (Join-Path $item.FullName 'worker-runtime.txt')
        if ($worker) { $workers += $worker }
    }
    foreach ($item in Get-ChildItem -LiteralPath $runtime -Directory -Force |
        Where-Object { $_.Name -cmatch '^worker-[0-9a-f]{12}$' -and $workers -notcontains $_.Name }) {
        try {
            $processes = @(Get-DeploymentProcesses)
            if (Test-DeploymentInUse $item $processes) {
                Write-Warning "Keeping active runtime $($item.FullName)"
                continue
            }
            Remove-DeploymentEntry $item $runtime
        } catch {
            Write-Warning "Keeping runtime $($item.FullName): $_"
        }
    }
}
