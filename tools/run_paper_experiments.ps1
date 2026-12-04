# Runs every experiment the paper needs, one after another, on the lab PC, with nobody at
# the keyboard. Each step resumes where it stopped if the script is run again; a step that
# fails is tried once more after 5 minutes (a dropped L: drive often comes back), and if it
# fails again the next steps still run. The PC is kept awake (and the screen on) for the
# whole run. Progress is written to <Configurations>\_paper\chain_log.txt, and every step's
# full screen output to <Configurations>\_paper\logs\<step>.txt.
#
#   cd C:\Users\avs97\code\eri
#   powershell -ExecutionPolicy Bypass -File tools\run_paper_experiments.ps1
#
# Change the paths below if yours differ.

$Py       = "C:\Users\avs97\venvs\etm\Scripts\python.exe"   # the environment round2.py ran in
$EtmPy    = "C:\Users\avs97\venvs\etm\Scripts\python.exe"
$DfsPy    = "C:\Users\avs97\venvs\dfs\Scripts\python.exe"
$EtmRepo  = "C:\Users\avs97\code\etm"
$DfsRepo  = "C:\Users\avs97\code\dfs"
$Source   = "L:\ELP\Detectors\Other\Amogh\Dataset"
$Config   = "$Source\Configurations"
$Baseline = "C:\Users\avs97\baselines"
$Proposed = "$Config\_paper\raw\late_ens_plus_efficientnet_b0_x5"
$SpeedupGB = 100      # free GB needed on the Configurations drive before the speed-up step runs

$ErrorActionPreference = "Continue"
$Here = Split-Path -Parent $PSScriptRoot
Set-Location $Here
New-Item -ItemType Directory -Force -Path "$Config\_paper\logs" | Out-Null
$Log = "$Config\_paper\chain_log.txt"

function Say($text) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $text" | Tee-Object -FilePath $Log -Append | Out-Host }
$env:PYTHONUNBUFFERED = "1"      # show the scripts' progress as it happens

# A click in this window must not pause the run (Windows "QuickEdit" freezes a console on a click).
try {
    Add-Type -Namespace Win32 -Name Console -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern System.IntPtr GetStdHandle(int h);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(System.IntPtr h, out uint m);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(System.IntPtr h, uint m);
'@
    $h = [Win32.Console]::GetStdHandle(-10)
    $m = [uint32]0
    if ([Win32.Console]::GetConsoleMode($h, [ref]$m)) { [void][Win32.Console]::SetConsoleMode($h, (($m -band (-bnot [uint32]0x40)) -bor [uint32]0x80)) }
} catch { }

# Keep the PC awake and the screen on until this window closes (what video players do).
try {
    Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
    [void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000003")   # CONTINUOUS | SYSTEM_REQUIRED | DISPLAY_REQUIRED
    Say "keeping the PC awake until this window closes"
} catch { Say "WARNING could not ask Windows to stay awake: $_" }

# One step: its output goes to the screen and to logs\<name>.txt; tried twice if it fails.
function Step($name, [scriptblock]$body, [int]$tries = 2) {
    $file = "$Config\_paper\logs\" + ($name -replace '[^A-Za-z0-9_.-]', '_') + ".txt"
    for ($i = 1; $i -le $tries; $i++) {
        $t0 = Get-Date
        Say "START $name$(if ($i -gt 1) { " (try $i)" })"
        $global:LASTEXITCODE = 0
        $ok = $true
        try {
            & $body 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $file -Append | Out-Host
            if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) { $ok = $false }
        } catch {
            $ok = $false
            "$_" | Tee-Object -FilePath $file -Append | Out-Host
        }
        $mins = [int]((Get-Date) - $t0).TotalMinutes
        if ($ok) { Say "DONE $name after $mins min"; return $true }
        Say "FAILED $name after $mins min (exit code $LASTEXITCODE, see logs\$(Split-Path $file -Leaf))"
        if ($i -lt $tries) { Say "waiting 5 min, then trying $name again"; Start-Sleep -Seconds 300 }
    }
    Say "GIVING UP on $name; the next steps still run"
    return $false
}

# ---------------------------------------------------------------- checks before anything runs
Say "===== paper experiments: start ====="
$fatal = @()
if (-not (Test-Path $Py)) { $fatal += "Python not found: $Py" }
if (-not (Test-Path $Source)) { $fatal += "dataset not found: $Source (is L: connected?)" }
if (-not (Test-Path "$Config\_round2\final.json")) { $fatal += "round 2 has not finished: $Config\_round2\final.json is missing" }
if (-not (Test-Path "$Config\_round2\late_ens\results.json")) { $fatal += "round 2's late_ens result is missing" }
if ($fatal) {
    $fatal | ForEach-Object { Say "CANNOT START: $_" }
    Say "Fix the line(s) above and run the command again."
    exit 1
}
$gpu = & $Py -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')" 2>&1
Say "GPU seen by the main environment: $gpu"
if ("$gpu" -match "NONE|Error") { Say "WARNING the GPU is not available: everything will run on the processor and take far longer" }
$drive = (Get-Item $Config).PSDrive
$freeGB = if ($drive.Free) { [int]($drive.Free / 1GB) } else { -1 }
Say "free space on $($drive.Name): $freeGB GB"
$haveTools = (Test-Path $EtmRepo) -and (Test-Path $DfsRepo) -and (Test-Path $EtmPy) -and (Test-Path $DfsPy)
if (-not $haveTools) { Say "WARNING the published tools are not set up ($EtmRepo, $DfsRepo or their environments are missing): step 1 is skipped" }

# ---------------------------------------------------------------- 0. versions, for the methods section
Step "0 versions" {
    git rev-parse HEAD | Out-File "$Config\_paper\code_commit.txt"
    & $Py tools\env_versions.py | Out-File "$Config\_paper\env_ours.txt"
    if (Test-Path $EtmPy) { & $EtmPy tools\env_versions.py | Out-File "$Config\_paper\env_etm.txt" }
    if (Test-Path $DfsPy) { & $DfsPy tools\env_versions.py | Out-File "$Config\_paper\env_dfs.txt" }
    if (Test-Path $EtmRepo) { git -C $EtmRepo rev-parse HEAD | Out-File "$Config\_paper\etm_commit.txt" }
    if (Test-Path $DfsRepo) { git -C $DfsRepo rev-parse HEAD | Out-File "$Config\_paper\dfs_commit.txt" }
    $global:LASTEXITCODE = 0
} 1 | Out-Null

# ---------------------------------------------------------------- 1. the two published detectors, first
#   1a lists the files; 1b/1c run each tool on 2 files (minutes) so a wrong setting shows up
#   before the long runs; 1d EarthToolsMaker (about 4-6 h); 1e DeepForestSound (about 8-12 h).
#   They are scored next to ours in step 3, once our own raw files exist.
if ($haveTools) {
    Step "1a list files" { & $Py tools\baselines\compare.py list --source $Source --out $Baseline } | Out-Null
    $etmOk = Step "1b check EarthToolsMaker on 2 files" { & $EtmPy tools\baselines\run_etm.py --etm-repo $EtmRepo --list "$Baseline\files.tsv" --out "$Baseline\check_etm" --limit 2 }
    $dfsOk = Step "1c check DeepForestSound on 2 files" { & $DfsPy tools\baselines\run_dfs.py --dfs-repo $DfsRepo --list "$Baseline\files.tsv" --out "$Baseline\check_dfs" --limit 2 }
    if ($etmOk) { Step "1d EarthToolsMaker" { & $EtmPy tools\baselines\run_etm.py --etm-repo $EtmRepo --list "$Baseline\files.tsv" --out "$Baseline\etm" } | Out-Null }
    else { Say "SKIPPED 1d: the EarthToolsMaker check failed (logs\1b_*.txt)" }
    if ($dfsOk) { Step "1e DeepForestSound" { & $DfsPy tools\baselines\run_dfs.py --dfs-repo $DfsRepo --list "$Baseline\files.tsv" --out "$Baseline\dfs" } | Out-Null }
    else { Say "SKIPPED 1e: the DeepForestSound check failed (logs\1c_*.txt)" }
}

# ---------------------------------------------------------------- 2. our raw outputs and the analyses (about 2-4 h)
Step "2 paper_extras" { & $Py tools\paper_extras.py all --source $Source } | Out-Null

# ---------------------------------------------------------------- 3. score the published detectors next to ours
if ($haveTools) {
    Step "3 score published detectors" { & $Py tools\baselines\compare.py score --source $Source --out $Baseline --proposed $Proposed --ours "$Config\_study\final.json" } | Out-Null
}

# ---------------------------------------------------------------- 4-10. the longer studies
Step "4 rebuild seeds 10-14" { & $Py tools\rebuild.py --seed 10 --source $Source } | Out-Null
Step "5 rebuild seeds 20-24" { & $Py tools\rebuild.py --seed 20 --source $Source } | Out-Null
Step "6 checker window" { & $Py tools\checker_window.py --source $Source } | Out-Null
Step "7 data studies" { & $Py tools\data_studies.py --source $Source } | Out-Null
$freeGB = if ((Get-Item $Config).PSDrive.Free) { [int]((Get-Item $Config).PSDrive.Free / 1GB) } else { -1 }
if ($freeGB -ge $SpeedupGB -or $freeGB -lt 0) {
    Step "8 speed-up" { & $Py tools\speedup.py --source $Source } | Out-Null
} else {
    Say "SKIPPED 8 speed-up: only $freeGB GB free, it needs about $SpeedupGB GB. Free space and run: $Py tools\speedup.py --source $Source"
}
Step "9 rebuild seeds 30-34" { & $Py tools\rebuild.py --seed 30 --source $Source } | Out-Null

# ---------------------------------------------------------------- 10. tables over everything (minutes)
Step "10a rebuild summary" { & $Py tools\rebuild.py summary --source $Source } | Out-Null
Step "10b checker window summary" { & $Py tools\checker_window.py summary --source $Source } | Out-Null
Step "10c data studies summary" { & $Py tools\data_studies.py summary --source $Source } | Out-Null

Say "===== ALL FINISHED ====="
Select-String -Path $Log -Pattern "GIVING UP|SKIPPED|CANNOT" | ForEach-Object { Say "check: $($_.Line)" }
Get-ChildItem -Path $Config -Filter failed.txt -Recurse -Depth 3 -ErrorAction SilentlyContinue |
    Where-Object { $_.LastWriteTime -gt (Get-Item $Log).CreationTime } |
    ForEach-Object { Say "a part failed inside a step, see: $($_.FullName)" }
