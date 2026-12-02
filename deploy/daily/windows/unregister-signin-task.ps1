<#
.SYNOPSIS
    Removes the Windows tasks "MIST daily instance", "MIST gaming watch",
    "MIST extraction window" and "MIST health watch", for a rollback.

.DESCRIPTION
    Run it as:

        powershell -ExecutionPolicy Bypass -File <script>

    It removes the tasks that register-signin-task.ps1 registered, each only if it is
    registered, and nothing else. It does not stop the instance: `instance.py down --root
    <root>` does that, and `instance.py extraction off --root <root>` stops the extraction
    services. A watcher already running keeps running until sign-out.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Task = Get-ScheduledTask -TaskName 'MIST daily instance' -ErrorAction SilentlyContinue
if ($null -eq $Task) {
    Write-Output "No task named 'MIST daily instance' is registered."
}
else {
    Unregister-ScheduledTask -TaskName 'MIST daily instance' -Confirm:$false
    Write-Output "Removed the task 'MIST daily instance'."
}

$WatchTask = Get-ScheduledTask -TaskName 'MIST gaming watch' -ErrorAction SilentlyContinue
if ($null -eq $WatchTask) {
    Write-Output "No task named 'MIST gaming watch' is registered."
}
else {
    Unregister-ScheduledTask -TaskName 'MIST gaming watch' -Confirm:$false
    Write-Output "Removed the task 'MIST gaming watch'."
}

$NightTask = Get-ScheduledTask -TaskName 'MIST extraction window' -ErrorAction SilentlyContinue
if ($null -eq $NightTask) {
    Write-Output "No task named 'MIST extraction window' is registered."
}
else {
    Unregister-ScheduledTask -TaskName 'MIST extraction window' -Confirm:$false
    Write-Output "Removed the task 'MIST extraction window'."
}

$HealthTask = Get-ScheduledTask -TaskName 'MIST health watch' -ErrorAction SilentlyContinue
if ($null -eq $HealthTask) {
    Write-Output "No task named 'MIST health watch' is registered."
}
else {
    Unregister-ScheduledTask -TaskName 'MIST health watch' -Confirm:$false
    Write-Output "Removed the task 'MIST health watch'."
}
