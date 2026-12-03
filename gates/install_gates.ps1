# Install the integrated gates, never the worktree's uncommitted gates.
[CmdletBinding(SupportsShouldProcess=$true)]
param(
    [string]$TrustedMain,
    [string]$DeployRoot,
    [string]$ApprovalFile,
    [string]$Repository,
    [string]$Target,
    [string]$Python,
    [string]$NormalUserSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value,
    [string]$Git,
    [string]$Gh
)
$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('Target')) {
    $Target = $env:DEVENV_DEPLOY_GATE_HOME
    if (-not $Target) { $Target = [Environment]::GetEnvironmentVariable('LSS_DEPLOY_GATE_HOME') }
    if (-not $Target) { $Target = 'C:\ProgramData\DevEnv\gates' }
}
if (-not $Target) { throw 'Set DEVENV_DEPLOY_GATE_HOME (LSS_DEPLOY_GATE_HOME) or -Target' }
if (-not $Repository) { $Repository = Split-Path -Parent $PSScriptRoot }
$targetPath = [IO.Path]::GetFullPath($Target)
$pythonPath = if ($Python) { [IO.Path]::GetFullPath($Python) }
if ($pythonPath -match '["%!\r\n]' -or $targetPath -eq [IO.Path]::GetPathRoot($targetPath)) {
    throw 'Unsafe target or Python path'
}
$trustedSids = @('S-1-5-32-544', 'S-1-5-18',
    'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
$replaceRights = [Security.AccessControl.FileSystemRights]'Delete, DeleteSubdirectoriesAndFiles, ChangePermissions, TakeOwnership'
$parentRights = $replaceRights -bor [Security.AccessControl.FileSystemRights]'CreateDirectories, CreateFiles'
function Assert-AdministratorPath([string]$Path, [string]$DirectParent) {
    for ($cursor = $Path; $cursor; $cursor = [IO.Path]::GetDirectoryName($cursor)) {
        if ((Get-Item -LiteralPath $cursor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Administrator-controlled path has a reparse point: $cursor"
        }
        $acl = Get-Acl -LiteralPath $cursor
        $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
        $rights = if ($cursor -in @($Path, $DirectParent)) { $parentRights } else { $replaceRights }
        if ($owner -notin $trustedSids) { throw "Path requires administrator ownership: $cursor" }
        foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
            if ($rule.AccessControlType -eq 'Allow' -and $rule.IdentityReference.Value -notin $trustedSids -and
                -not ($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) -and
                ($rule.FileSystemRights -band $rights)) {
                throw "Path can be changed by a non-administrator: $cursor"
            }
        }
    }
}
function Resolve-GateGitPath([string]$Path) {
    $directory = Split-Path -Parent $Path
    $location = Split-Path -Leaf $directory
    if ($location -notin @('cmd', 'bin')) { return $Path }

    # Git for Windows ships identical launchers in cmd and the top-level bin.
    $root = Split-Path -Parent $directory
    $executables = @(foreach ($arch in @('mingw64', 'mingw32', 'ucrt64', 'clangarm64')) {
        $candidate = Join-Path $root "$arch/bin/git.exe"
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $candidate }
    })
    if ($location -eq 'bin' -and $executables.Count -eq 0 -and
        -not (Test-Path -LiteralPath (Join-Path $root 'cmd/git.exe') -PathType Leaf)) { return $Path }
    if ($executables.Count -ne 1) {
        throw 'Cannot identify the Git for Windows executable. Put its real executable on PATH.'
    }
    return [IO.Path]::GetFullPath($executables[0])
}
function Get-GateToolRecord([string]$Name, [string]$Path) {
    $unsafePath = '["%!\r\n]'
    if ($Path -match $unsafePath) { throw "Unsafe $Name path" }
    $Path = [IO.Path]::GetFullPath($Path)
    if ($Name -eq 'git') { $Path = Resolve-GateGitPath $Path }
    if ($Path -match $unsafePath) { throw "Unsafe $Name path" }
    Assert-AdministratorPath $Path (Split-Path -Parent $Path)
    # Hash the open stream so provider resolution cannot suppress the read under -WhatIf.
    $stream = [IO.File]::OpenRead($Path)
    try {
        return @{path=$Path; sha256=(Get-FileHash -InputStream $stream -Algorithm SHA256).Hash.ToLowerInvariant()}
    } finally {
        $stream.Dispose()
    }
}
function Resolve-GateToolPath([string]$Name, [string]$Path) {
    if ($Path) { return $Path }
    $command = Get-Command -Name "$Name.exe" -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $command) { throw "Cannot find $Name.exe in the administrator's PATH" }
    return $command.Path
}
$plan = [ordered]@{ trusted_main=$TrustedMain; repository=$Repository; target=$targetPath;
    python=$pythonPath; source='gates/'; manifest='gates-manifest.json';
    acl='Administrators and SYSTEM: FullControl; normal user: ReadAndExecute';
    normal_user_sid=$NormalUserSid; elevation_required=$true; mutates=(-not $WhatIfPreference) }
if (-not $WhatIfPreference) {
    $principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Elevation required; no files were changed'
    }
    if (-not $PSCmdlet.ShouldProcess($targetPath, 'Install integrated gate copy and protect ACL')) { return }
}
$tools = [ordered]@{}
$toolPaths = [ordered]@{git=$Git; gh=$Gh}
foreach ($name in $toolPaths.Keys) {
    $path = $null
    try {
        $path = Resolve-GateToolPath $name $toolPaths[$name]
        $tools[$name] = Get-GateToolRecord $name $path
    } catch {
        if (-not $WhatIfPreference) { throw }
        $tools[$name] = @{path=$path; refused=$_.Exception.Message}
    }
}
$gitPath = if ($tools.git.sha256) { $tools.git.path }
if (-not $WhatIfPreference -or $TrustedMain) {
    if ($TrustedMain -cnotmatch '^[0-9a-f]{40}$') { throw 'Supply -TrustedMain verified out of band.' }
    if (-not $gitPath) { throw "Git executable was refused: $($tools.git.refused)" }
    $commit = (& $gitPath --no-replace-objects -C $Repository rev-parse --verify "$TrustedMain`^{commit}")
    if ($LASTEXITCODE -ne 0 -or $commit -cne $TrustedMain) { throw 'Trusted main commit is unavailable' }
    if (-not $DeployRoot) {
        $layout = & $gitPath --no-replace-objects -C $Repository cat-file blob "${commit}:gates/deploy-layout.json"
        if ($LASTEXITCODE -ne 0) { throw 'Cannot read the trusted deployment layout' }
        $variable = (($layout -join "`n") | ConvertFrom-Json).environment.deploy_root
        if ($variable -isnot [string] -or $variable -cnotmatch '^[A-Z][A-Z0-9_]*$') {
            throw 'Invalid deployment root environment variable in the trusted layout'
        }
        $DeployRoot = [Environment]::GetEnvironmentVariable($variable)
    }
}
if ($WhatIfPreference) {
    $plan.deploy_root = $DeployRoot
    $plan.tools = $tools
    # Refusal reasons can be localized; print the plan as UTF-8 whatever the console code page is.
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $plan | ConvertTo-Json -Depth 3
    return
}
if (-not $DeployRoot -or -not $ApprovalFile) { throw 'Supply -DeployRoot (or its configured variable) and -ApprovalFile.' }
$deployPath = [IO.Path]::GetFullPath($DeployRoot)
if (-not (Test-Path -LiteralPath $deployPath -PathType Container)) { throw 'Deployment root must exist.' }
$approvals = Get-Content -LiteralPath $ApprovalFile -Raw | ConvertFrom-Json -AsHashtable
if ($approvals -isnot [System.Collections.IDictionary]) { throw 'Expected a bundle-to-receipt map.' }
foreach ($approval in $approvals.GetEnumerator()) {
    $record = $approval.Value
    if ($approval.Key -cnotmatch '^[0-9a-f]{64}$' -or
        $record -isnot [System.Collections.IDictionary] -or
        $record.source_commit -cnotmatch '^[0-9a-f]{40}$' -or
        $record.acceptance_sha256 -cnotmatch '^[0-9a-f]{64}$' -or
        $record.independent_review -isnot [bool] -or -not $record.independent_review) {
        throw 'Invalid approved bundle or acceptance receipt digest.'
    }
}
if (-not $pythonPath -or -not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw 'Supply -Python with an administrator-controlled Python installation.'
}
# Reject links at the destination and every existing ancestor before any write.
$cursor = $targetPath
while ($cursor) {
    if (Test-Path -LiteralPath $cursor) {
        if ((Get-Item -LiteralPath $cursor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Destination has a reparse ancestor'
        }
    }
    $parent = [IO.Path]::GetDirectoryName($cursor)
    if ($parent -eq $cursor) { break }
    $cursor = $parent
}
foreach ($record in $approvals.Values) {
    & $gitPath --no-replace-objects -C $Repository merge-base --is-ancestor $record.source_commit $commit
    if ($LASTEXITCODE -ne 0) { throw 'Approved build is outside the trusted main history' }
}
$repositoryGitDir = (& $gitPath -C $Repository rev-parse --path-format=absolute --git-common-dir).Trim()
if ($LASTEXITCODE -ne 0 -or -not [IO.Path]::IsPathFullyQualified($repositoryGitDir)) {
    throw 'Cannot locate the common Git directory'
}
$entries = @(& $gitPath --no-replace-objects -C $Repository ls-tree -r $commit -- gates/)
if ($LASTEXITCODE -ne 0 -or $entries.Count -eq 0) { throw 'Missing gates tree' }
$files = @()
foreach ($entry in $entries) {
    if ($entry -notmatch '^100(?:644|755) blob ([0-9a-f]+)\t(gates/[A-Za-z0-9_./-]+)$') { throw 'Unsupported gate entry' }
    $relative = $Matches[2].Substring(6)
    if ($relative.Split('/') -contains '..') { throw 'Unsafe gate path' }
    $files += @{path=$relative; blob=$Matches[1]}
}
# An existing directory can contain a hard link to a file outside it.
# Install a fresh copy beside it and publish only after every file is written.
if (Test-Path -LiteralPath $targetPath) { throw 'Choose a fresh target directory for this gate installation.' }
function New-GateAcl([bool]$Directory) {
    $acl = if ($Directory) { [Security.AccessControl.DirectorySecurity]::new() } else { [Security.AccessControl.FileSecurity]::new() }
    $acl.SetAccessRuleProtection($true, $false)
    $admin = [Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
    $acl.SetOwner($admin)
    $inherit = if ($Directory) { [Security.AccessControl.InheritanceFlags]'ContainerInherit, ObjectInherit' } else { [Security.AccessControl.InheritanceFlags]::None }
    foreach ($pair in @(@('S-1-5-32-544','FullControl'), @('S-1-5-18','FullControl'), @($NormalUserSid,'ReadAndExecute'))) {
        $rule = [Security.AccessControl.FileSystemAccessRule]::new(
            [Security.Principal.SecurityIdentifier]::new($pair[0]), [Security.AccessControl.FileSystemRights]$pair[1],
            $inherit, [Security.AccessControl.PropagationFlags]::None, [Security.AccessControl.AccessControlType]::Allow)
        $acl.AddAccessRule($rule)
    }
    return $acl
}
$parent = Split-Path $targetPath -Parent
if (-not (Test-Path -LiteralPath $parent -PathType Container)) { throw 'Gate target parent must exist.' }
# A child ACL alone cannot stop replacement by a user who controls its parent.
# Require an administrator-controlled parent and refuse replace rights on ancestors.
Assert-AdministratorPath $parent $parent
Assert-AdministratorPath $pythonPath (Split-Path -Parent $pythonPath)
$staging = Join-Path $parent ('.gates-' + [guid]::NewGuid().ToString('N'))
[IO.FileSystemAclExtensions]::Create([IO.DirectoryInfo]::new($staging), (New-GateAcl $true))
$manifest = [ordered]@{schema_version=2; source_commit=$commit; repository_git_dir=$repositoryGitDir;
    python=$pythonPath; deploy_root=$deployPath; approved_receipts=$approvals; tools=$tools; files=@()}
foreach ($file in $files) {
    $destination = Join-Path $staging $file.path
    New-Item -ItemType Directory -Path (Split-Path $destination -Parent) -Force | Out-Null
    $start = [Diagnostics.ProcessStartInfo]::new($gitPath)
    foreach ($arg in @('--no-replace-objects', '-C', $Repository, 'cat-file', 'blob', $file.blob)) { $start.ArgumentList.Add($arg) }
    $start.UseShellExecute = $false; $start.CreateNoWindow = $true; $start.RedirectStandardOutput = $true
    $process = [Diagnostics.Process]::Start($start)
    try {
        $stream = [IO.File]::Open($destination, 'CreateNew', 'Write', 'None')
        try { $process.StandardOutput.BaseStream.CopyTo($stream) } finally { $stream.Dispose() }
        $process.WaitForExit()
        if ($process.ExitCode -ne 0) { throw 'Cannot read gate blob' }
    } finally { $process.Dispose() }
    if ($file.path -like '*.cmd') {
        # Entry points from before the rename carry the former marker.
        $text = [IO.File]::ReadAllText($destination).Replace('__DEVENV_GATE_PYTHON__', $pythonPath).Replace('__LSS_GATE_PYTHON__', $pythonPath)
        [IO.File]::WriteAllText($destination, $text, [Text.UTF8Encoding]::new($false))
    }
    $manifest.files += @{path=$file.path; source_blob=$file.blob; sha256=(Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()}
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $staging 'gates-manifest.json') -Encoding utf8
[IO.Directory]::Move($staging, $targetPath)
$manifest | ConvertTo-Json -Depth 6
