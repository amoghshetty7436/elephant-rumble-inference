# Runs every experiment the paper still needs, one after another, on the lab PC.
# Each step resumes where it stopped if the script is run again, and a failed step does
# not stop the ones after it. Progress is printed and also written to
# <Configurations>\_paper\chain_log.txt.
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

New-Item -ItemType Directory -Force -Path "$Config\_paper" | Out-Null
$Log = "$Config\_paper\chain_log.txt"

function Step($name, [scriptblock]$body) {
    $t0 = Get-Date
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm') START $name" | Tee-Object -FilePath $Log -Append
    $global:LASTEXITCODE = 0
    try {
        & $body
        $ok = ($LASTEXITCODE -eq 0 -or $null -eq $LASTEXITCODE)
    } catch {
        $ok = $false
        $global:LASTEXITCODE = 1
        "$_" | Tee-Object -FilePath $Log -Append
    }
    $mins = [int]((Get-Date) - $t0).TotalMinutes
    $state = if ($ok) { "DONE" } else { "FAILED (the next steps still run)" }
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $state $name after $mins min" | Tee-Object -FilePath $Log -Append
}

# Software versions and the exact code commit, kept for the paper's methods section
Step "0 versions" {
    git rev-parse HEAD | Out-File "$Config\_paper\code_commit.txt"
    & $Py -m pip freeze | Out-File "$Config\_paper\env_ours.txt"
    if (Test-Path $EtmPy) { & $EtmPy -m pip freeze | Out-File "$Config\_paper\env_etm.txt" }
    if (Test-Path $DfsPy) { & $DfsPy -m pip freeze | Out-File "$Config\_paper\env_dfs.txt" }
    if (Test-Path $EtmRepo) { git -C $EtmRepo rev-parse HEAD | Out-File "$Config\_paper\etm_commit.txt" }
    if (Test-Path $DfsRepo) { git -C $DfsRepo rev-parse HEAD | Out-File "$Config\_paper\dfs_commit.txt" }
}

# 1. The two published detectors on our test days, first.
#    1a lists the files; 1b/1c run each tool on 2 files as a quick check (minutes) so a wrong
#    setting shows up before the long runs; 1d EarthToolsMaker (about 4-6 h); 1e DeepForestSound
#    (GPU, about 8-12 h); 1f scores both and our model with the same ELP matching rule.
if ((Test-Path $EtmRepo) -and (Test-Path $DfsRepo)) {
    Step "1a list files" { & $Py tools\baselines\compare.py list --source $Source --out $Baseline }
    Step "1b check EarthToolsMaker on 2 files" { & $EtmPy tools\baselines\run_etm.py --etm-repo $EtmRepo --list "$Baseline\files.tsv" --out "$Baseline\check_etm" --limit 2 }
    $etmOk = ($LASTEXITCODE -eq 0)
    Step "1c check DeepForestSound on 2 files" { & $DfsPy tools\baselines\run_dfs.py --dfs-repo $DfsRepo --list "$Baseline\files.tsv" --out "$Baseline\check_dfs" --limit 2 }
    $dfsOk = ($LASTEXITCODE -eq 0)
    if ($etmOk) { Step "1d EarthToolsMaker" { & $EtmPy tools\baselines\run_etm.py --etm-repo $EtmRepo --list "$Baseline\files.tsv" --out "$Baseline\etm" } }
    else { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') SKIPPED 1d: the EarthToolsMaker check failed, see above" | Tee-Object -FilePath $Log -Append }
    if ($dfsOk) { Step "1e DeepForestSound" { & $DfsPy tools\baselines\run_dfs.py --dfs-repo $DfsRepo --list "$Baseline\files.tsv" --out "$Baseline\dfs" } }
    else { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') SKIPPED 1e: the DeepForestSound check failed, see above" | Tee-Object -FilePath $Log -Append }
    Step "1f score baselines" { & $Py tools\baselines\compare.py score --source $Source --out $Baseline --ours "$Config\_study\final.json" }
} else {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm') SKIPPED 1: $EtmRepo or $DfsRepo missing (see results\baselines\run-baselines-steps.md, steps 1-4)" | Tee-Object -FilePath $Log -Append
}

# 2. Raw outputs of our models (every detection, every rumble, PR curves), confidence intervals,
#    ensemble size, score combination, matching rule, breakdown (about 2-4 h)
Step "2 paper_extras" { & $Py tools\paper_extras.py all --source $Source }

# 3. First rebuild of the final model with new seeds (about 10-15 h)
Step "3 rebuild seeds 10-14" { & $Py tools\rebuild.py --seed 10 --source $Source }

# 4. Second rebuild (about 10-15 h)
Step "4 rebuild seeds 20-24" { & $Py tools\rebuild.py --seed 20 --source $Source }

# 5. Checker window length: 16, 24, 48, 64 s next to the final 32 s (about 1-2 days)
Step "5 checker window" { & $Py tools\checker_window.py --source $Source }

# 6. Training data: 25% and 50% of the training days, and 3 leave-sites-out runs (about 1 day)
Step "6 data studies" { & $Py tools\data_studies.py --source $Source }

# 7. Speed-up factor: AVES 16x-64x, Dasheng 8x and 32x (about 1-2 days; resumes, skips what is done;
#    needs about 80 GB free while one speed's fingerprints exist)
Step "7 speed-up" { & $Py tools\speedup.py --source $Source }

# 8. Third rebuild (about 10-15 h), so the spread of the final model rests on 4 builds
Step "8 rebuild seeds 30-34" { & $Py tools\rebuild.py --seed 30 --source $Source }

# 9. Tables over everything above (minutes)
Step "9a rebuild summary" { & $Py tools\rebuild.py summary --source $Source }
Step "9b checker window summary" { & $Py tools\checker_window.py summary --source $Source }
Step "9c data studies summary" { & $Py tools\data_studies.py summary --source $Source }

"$(Get-Date -Format 'yyyy-MM-dd HH:mm') ALL FINISHED" | Tee-Object -FilePath $Log -Append
