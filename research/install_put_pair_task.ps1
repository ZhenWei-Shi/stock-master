param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Database,
    [Parameter(Mandatory)][string]$CredentialPath
)
$ErrorActionPreference = 'Stop'
$name = 'Wiki-PutSpread-Paired-Shadow-v1'
if ((Get-TimeZone).Id -ne 'Eastern Standard Time') { throw 'These weekly triggers require the Eastern time zone.' }
$runner = Join-Path $PSScriptRoot 'run_put_pair.ps1'
$paths = @($Python, $Database, $CredentialPath, $runner) | ForEach-Object {
    if (!(Test-Path -LiteralPath $_ -PathType Leaf)) { throw "Required input missing: $_" }
    (Resolve-Path -LiteralPath $_).Path
}
$hours = @('09:45','10:30','11:05','11:35','12:05','12:35','13:05','13:35','14:10','14:35','15:05','15:30')
$triggers = foreach ($hhmm in $hours) {
    New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $hhmm
}
$argsLine = '-NoProfile -NonInteractive -WindowStyle Hidden -File "{0}" -Python "{1}" -Database "{2}" -CredentialPath "{3}"' -f $paths[3],$paths[0],$paths[1],$paths[2]
$action = New-ScheduledTaskAction -Execute (Join-Path $PSHOME 'powershell.exe') -Argument $argsLine
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
# Register without -Force so an existing task cannot be overwritten.
Register-ScheduledTask -TaskName $name -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Description 'Read-only prospective put-spread research: ETF scan vs fixed TLT.'
