# Run release acceptance once using the signed-in user's standard token.
param(
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$EvidenceDir,
    [Parameter(Mandatory)][string]$RealInput,
    [string]$Python = (Get-Command python.exe -CommandType Application -ErrorAction Stop).Source
)
$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$runner = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'run_acceptance.py')).Path
$Python = (Resolve-Path -LiteralPath $Python).Path
$pythonw = (Resolve-Path -LiteralPath (Join-Path (Split-Path -Parent $Python) 'pythonw.exe')).Path
$Exe = (Resolve-Path -LiteralPath $Exe).Path
$RealInput = (Resolve-Path -LiteralPath $RealInput).Path
$EvidenceDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($EvidenceDir)
$EvidenceDir = [IO.Directory]::CreateDirectory($EvidenceDir).FullName
$name = 'audio-next-acceptance-' + [guid]::NewGuid().ToString('N')
$log = Join-Path $EvidenceDir ($name + '.log')

# pythonw starts without a window. Give Python a hidden console that its children can inherit.
$launch = @'
import subprocess
import sys
import traceback

with open(sys.argv[1], 'x', encoding='utf-8') as log:
    startup = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=subprocess.SW_HIDE)
    try:
        sys.exit(subprocess.call(sys.argv[2:], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE))
    except OSError:
        traceback.print_exc(file=log)
        sys.exit(1)
'@
# These arguments contain no double quotes. Escape trailing backslashes for Windows argument parsing.
$arguments = @('-B', '-c', $launch, $log, $Python, '-B', '-u', '-X', 'utf8', $runner, '--exe', $Exe,
    '--deployed-worker', '--evidence-dir', $EvidenceDir, '--real-input', $RealInput) | ForEach-Object {
    '"' + ($_ -replace '(\\+)$', '$1$1') + '"'
}
$action = New-ScheduledTaskAction -Execute $pythonw -Argument ($arguments -join ' ') -WorkingDirectory $repo
$user = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Principal $principal | Out-Null
try {
    $previousRun = (Get-ScheduledTaskInfo -TaskName $name).LastRunTime
    Start-ScheduledTask -TaskName $name
    $startDeadline = (Get-Date).AddSeconds(60)
    do {
        Start-Sleep -Milliseconds 250
        $info = Get-ScheduledTaskInfo -TaskName $name
        $state = (Get-ScheduledTask -TaskName $name).State
        $started = $info.LastRunTime -ne $previousRun
        if (-not $started -and (Get-Date) -ge $startDeadline) {
            throw "Task did not start (Task Scheduler result $($info.LastTaskResult)): $name"
        }
    } until ($started -and $state -notin @('Running', 'Queued'))
    $result = (Get-ScheduledTaskInfo -TaskName $name).LastTaskResult
} finally {
    try {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false
    } catch {
        Write-Warning "Could not unregister task ${name}: $_" -WarningAction Continue
    }
    try {
        if (-not (Test-Path -LiteralPath $log)) { throw "Task produced no log: $log" }
        Get-Content -LiteralPath $log -Encoding UTF8
    } catch {
        Write-Warning "Could not read task log ${log}: $_" -WarningAction Continue
    }
}
exit $result
