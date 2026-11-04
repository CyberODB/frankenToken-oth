# Called by the desktop launchers. Both builds share daemon port 19000, so a daemon left running
# by the other build would be silently reused. Exit 0 = go ahead, exit 1 = user cancelled.
param([string]$Build)
$c = Get-NetTCPConnection -LocalPort 19000 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $c) { exit 0 }
$p = Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)"
Add-Type -AssemblyName System.Windows.Forms
$msg = "A FreeToken daemon is already running (pid $($p.ProcessId), started $($p.CreationDate)).`n`n" +
       "It may belong to the other build, and $Build would attach to it.`n`n" +
       "Yes = stop it (and any loaded model) and continue`nNo = continue and attach to it`nCancel = don't launch"
$r = [System.Windows.Forms.MessageBox]::Show($msg, "FreeToken $Build", 'YesNoCancel', 'Warning')
if ($r -eq 'Cancel') { exit 1 }
if ($r -eq 'Yes') {
    taskkill /PID $p.ProcessId /T /F | Out-Null
    Start-Sleep -Seconds 2
}
exit 0
