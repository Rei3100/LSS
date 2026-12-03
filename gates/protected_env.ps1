# PowerShell counterpart to the deployment path handling in protected_env.py.
function Get-DeployGateHomeOverride {
    $new = [Environment]::GetEnvironmentVariable('DEVENV_DEPLOY_GATE_HOME')
    $old = [Environment]::GetEnvironmentVariable('LSS_DEPLOY_GATE_HOME')
    if ($new -and $old -and -not [string]::Equals($new, $old, [StringComparison]::Ordinal)) {
        $same = $false
        if ($new -notmatch '^[\\/]{2}[?.][\\/]' -and $old -notmatch '^[\\/]{2}[?.][\\/]') {
            try {
                $newPath = [IO.Path]::GetFullPath($new).TrimEnd('\').ToLowerInvariant()
                $oldPath = [IO.Path]::GetFullPath($old).TrimEnd('\').ToLowerInvariant()
            } catch {
                throw 'Cannot compare DEVENV_DEPLOY_GATE_HOME and LSS_DEPLOY_GATE_HOME'
            }
            $same = $new.StartsWith('~') -eq $old.StartsWith('~') -and
                [string]::Equals($newPath, $oldPath, [StringComparison]::Ordinal)
        }
        if (-not $same) {
            throw 'DEVENV_DEPLOY_GATE_HOME and LSS_DEPLOY_GATE_HOME name different values; set only one of them or give both the same value'
        }
    }
    if ($new) { return $new }
    if ($old) { return $old }
}
