# Scores every test again without the recordings listed in dataset_configs.EXCLUDED_TEST_FILES
# (faulty labels), after run_paper_experiments.ps1 has finished. Nothing is retrained: the saved
# models are scored on the tests again. A copy of every result scored with those recordings is
# kept first, in <Configurations>\_archive_with_<recording>. Same keep-awake, retries and logs as
# the main run.
#
#   cd C:\Users\avs97\code\eri
#   powershell -ExecutionPolicy Bypass -File tools\rescore_tests.ps1
#
# The speed-up study cannot be rescored (its fingerprints were deleted after its tests, to save
# disk); its tests keep the recording, which every speed misses alike.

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
$Log = "$Config\_paper\chain_log.txt"   # the same log as the main run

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

# ---------------------------------------------------------------- checks
Say "===== rescore without the test recordings left out (dataset_configs.EXCLUDED_TEST_FILES) ====="
$left = & $Py -c "import sys; sys.path.insert(0, 'tools'); import dataset_configs as dc; print(', '.join(dc.EXCLUDED_TEST_FILES))" 2>&1
Say "left out: $left"
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'rebuild\.py|checker_window\.py|data_studies\.py|paper_extras\.py|speedup\.py|round2\.py' }
if ($running) { Say "CANNOT START: the paper run is still going (wait for ALL FINISHED, then run this again)"; exit 1 }
if (-not (Test-Path "$Config\_round2\final.json")) { Say "CANNOT START: $Config\_round2\final.json is missing"; exit 1 }

# ---------------------------------------------------------------- 0. keep a copy of every result scored with the file
$tag = "with_" + (($left -split ',\s*') -join '_')
$Keep = "$Config\_archive_$tag"
Step "0 keep a copy of the old results in $Keep" {
    New-Item -ItemType Directory -Force -Path $Keep | Out-Null
    foreach ($d in @("_round2") + (Get-ChildItem $Config -Directory -Filter "_rebuild_seed*" | ForEach-Object Name)) {
        New-Item -ItemType Directory -Force -Path "$Keep\$d" | Out-Null
        foreach ($f in "final.json", "round2_final.md") { if (Test-Path "$Config\$d\$f") { Copy-Item "$Config\$d\$f" "$Keep\$d\" -Force } }
    }
    if (Test-Path "$Config\_checker_window") {
        Get-ChildItem "$Config\_checker_window" -Directory | ForEach-Object {
            New-Item -ItemType Directory -Force -Path "$Keep\_checker_window\$($_.Name)" | Out-Null
            foreach ($f in "final.json", "round2_final.md") { if (Test-Path "$($_.FullName)\$f") { Copy-Item "$($_.FullName)\$f" "$Keep\_checker_window\$($_.Name)\" -Force } }
        }
    }
    if (Test-Path "$Config\_data_study") {
        Get-ChildItem "$Config\_data_study" -Directory | ForEach-Object {
            New-Item -ItemType Directory -Force -Path "$Keep\_data_study\$($_.Name)" | Out-Null
            if (Test-Path "$($_.FullName)\results.json") { Copy-Item "$($_.FullName)\results.json" "$Keep\_data_study\$($_.Name)\" -Force }
        }
    }
    New-Item -ItemType Directory -Force -Path "$Keep\_paper" | Out-Null
    Get-ChildItem "$Config\_paper" -Exclude "logs", "chain_log.txt" | Copy-Item -Destination "$Keep\_paper\" -Recurse -Force
    if (Test-Path "$Baseline\baselines.md") {
        New-Item -ItemType Directory -Force -Path "$Keep\baselines" | Out-Null
        Copy-Item "$Baseline\baselines.md", "$Baseline\baselines.json" "$Keep\baselines\" -Force -ErrorAction SilentlyContinue
        if (Test-Path "$Baseline\curves") { Copy-Item "$Baseline\curves" "$Keep\baselines\" -Recurse -Force }
    }
    $global:LASTEXITCODE = 0
} 1 | Out-Null

# ---------------------------------------------------------------- 1-6. score the tests again (nothing is retrained)
Step "R1 round 2 tests" { & $Py tools\round2.py final --source $Source } | Out-Null
foreach ($d in Get-ChildItem $Config -Directory -Filter "_rebuild_seed*") {
    $seed = $d.Name.Substring("_rebuild_seed".Length)
    Step "R2 rebuild seeds $seed tests" { & $Py tools\rebuild.py --seed $seed --source $Source } | Out-Null
}
Step "R3 checker window tests" { & $Py tools\checker_window.py --source $Source } | Out-Null
Step "R4 data studies" { & $Py tools\data_studies.py --source $Source } | Out-Null
Step "R5 paper_extras" { & $Py tools\paper_extras.py all --source $Source } | Out-Null
if (Test-Path "$Baseline\files.tsv") {
    Step "R6 score published detectors" { & $Py tools\baselines\compare.py score --source $Source --out $Baseline --proposed $Proposed --ours "$Config\_study\final.json" } | Out-Null
}
Step "R7a rebuild summary" { & $Py tools\rebuild.py summary --source $Source } | Out-Null
Step "R7b checker window summary" { & $Py tools\checker_window.py summary --source $Source } | Out-Null
Step "R7c data studies summary" { & $Py tools\data_studies.py summary --source $Source } | Out-Null

Say "===== RESCORE FINISHED (old results kept in $Keep) ====="
Select-String -Path $Log -Pattern "GIVING UP|CANNOT" | Select-Object -Last 10 | ForEach-Object { Say "check: $($_.Line)" }
