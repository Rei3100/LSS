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
$gateHome = $env:LSS_DEPLOY_GATE_HOME
if (-not $gateHome -and $env:LSS_PRIVATE_ROOT) { $gateHome = Join-Path $env:LSS_PRIVATE_ROOT 'bin' }
if (-not $gateHome) { throw 'Set LSS_DEPLOY_GATE_HOME to locate the installed deployment gate.' }
$gate = Join-Path $gateHome 'deploy-gated.cmd'
if (-not (Test-Path -LiteralPath $gate -PathType Leaf)) { throw 'Install the protected deployment gate first.' }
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
