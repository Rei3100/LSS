# Select a release through the installed gate. This script never writes deployment files.
[CmdletBinding(DefaultParameterSetName='Candidate')]
param(
    [Parameter(Mandatory, ParameterSetName='Candidate')][string]$Candidate,
    [Parameter(ParameterSetName='Candidate')][string]$Repository,
    [Parameter(ParameterSetName='Candidate')][switch]$Recover,
    [Parameter(Mandatory, ParameterSetName='Rollback')][string]$Rollback,
    [Parameter(Mandatory, ParameterSetName='Launch')][switch]$Launch,
    [Parameter(ParameterSetName='Launch')][switch]$Diagnostic,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
. (Join-Path (Split-Path -Parent $PSScriptRoot) 'gates/protected_env.ps1')
$gateHome = Get-DeployGateHomeOverride
$checkOwner = -not $gateHome
if ($checkOwner) { $gateHome = 'C:\ProgramData\DevEnv\gates' }
$gateHome = [IO.Path]::GetFullPath($gateHome)
$gate = Join-Path $gateHome 'deploy-gated.cmd'
if (-not (Test-Path -LiteralPath $gate -PathType Leaf)) { throw 'Install the protected deployment gate first.' }
# At the fixed path, run only a gate that an ordinary user cannot have placed or replaced: the gate
# directory, its parent and the entry point must be owned by and writable only by Administrators, SYSTEM or
# TrustedInstaller. An explicit DEVENV_DEPLOY_GATE_HOME (LSS_DEPLOY_GATE_HOME) selects a test installation.
$trusted = @('S-1-5-32-544', 'S-1-5-18', 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
$writeRights = [Security.AccessControl.FileSystemRights]'Delete, DeleteSubdirectoriesAndFiles, ChangePermissions, TakeOwnership, CreateDirectories, CreateFiles'
foreach ($path in @(if ($checkOwner) { $gate, $gateHome, [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($gateHome)) })) {
    if ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw "The deployment gate path has a reparse point: $path"
    }
    $acl = Get-Acl -LiteralPath $path
    if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -notin $trusted) {
        throw "The deployment gate is not administrator-owned: $path"
    }
    foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
        if ($rule.AccessControlType -eq 'Allow' -and $rule.IdentityReference.Value -notin $trusted -and
            -not ($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) -and
            ($rule.FileSystemRights -band $writeRights)) {
            throw "The deployment gate is writable by a non-administrator: $path"
        }
    }
}
$layoutPath = Join-Path $gateHome 'deploy-layout.json'
$requestVariable = (Get-Content -Raw -LiteralPath $layoutPath -Encoding UTF8 | ConvertFrom-Json).environment.request
if ($requestVariable -isnot [string] -or $requestVariable -cnotmatch '^[A-Z][A-Z0-9_]*$') {
    throw 'Invalid deployment request environment variable in the installed layout.'
}
$arguments = @(switch ($PSCmdlet.ParameterSetName) {
    'Rollback' { @('--rollback', $Rollback) }
    'Launch' { '--launch'; if ($Diagnostic) { '--diagnostic' } }
    'Candidate' {
        if (-not $Repository) { $Repository = Split-Path -Parent $PSScriptRoot }
        @('--repo', $Repository, '--candidate', $Candidate)
        if ($Recover) { '--recover' }
    }
})
if ($CheckOnly) { $arguments += '--check-only' }
# Pass data through the environment, without cmd.exe interpreting paths as command text.
$previousRequest = [Environment]::GetEnvironmentVariable($requestVariable)
[Environment]::SetEnvironmentVariable($requestVariable, (ConvertTo-Json -Compress -InputObject @($arguments)))
try {
    & $gate
    $status = $LASTEXITCODE
} finally {
    [Environment]::SetEnvironmentVariable($requestVariable, $previousRequest)
}
exit $status
