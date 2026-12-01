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
    try {
        & $body
        $ok = ($LASTEXITCODE -eq 0 -or $null -eq $LASTEXITCODE)
    } catch {
        $ok = $false
        "$_" | Tee-Object -FilePath $Log -Append
    }
    $mins = [int]((Get-Date) - $t0).TotalMinutes
    $state = if ($ok) { "DONE" } else { "FAILED (the next steps still run)" }
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $state $name after $mins min" | Tee-Object -FilePath $Log -Append
}

# 1. Confidence intervals, ensemble size, score combination, matching rule, breakdown (about 2-4 h)
Step "1 paper_extras" { & $Py tools\paper_extras.py all --source $Source }

# 2. First rebuild of the final model with new seeds (about 10-15 h)
Step "2 rebuild seeds 10-14" { & $Py tools\rebuild.py --seed 10 --source $Source }

# 3. Published detectors on our test days: EarthToolsMaker (about 4-6 h), then DeepForestSound (GPU, about 8-12 h)
if ((Test-Path $EtmRepo) -and (Test-Path $DfsRepo)) {
    Step "3a list files" { & $Py tools\baselines\compare.py list --source $Source --out $Baseline }
    Step "3b EarthToolsMaker" { & $EtmPy tools\baselines\run_etm.py --etm-repo $EtmRepo --list "$Baseline\files.tsv" --out "$Baseline\etm" }
    Step "3c DeepForestSound" { & $DfsPy tools\baselines\run_dfs.py --dfs-repo $DfsRepo --list "$Baseline\files.tsv" --out "$Baseline\dfs" }
    Step "3d score baselines" { & $Py tools\baselines\compare.py score --source $Source --out $Baseline --ours "$Config\_study\final.json" }
} else {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm') SKIPPED 3: $EtmRepo or $DfsRepo missing (see results\baselines\run-baselines-steps.md, steps 1-4)" | Tee-Object -FilePath $Log -Append
}

# 4. Second rebuild (about 10-15 h); the last step, so it can be dropped if time runs out
Step "4 rebuild seeds 20-24" { & $Py tools\rebuild.py --seed 20 --source $Source }

# 5. Round 2 and the rebuilds side by side (a minute)
Step "5 rebuild summary" { & $Py tools\rebuild.py summary --source $Source }

"$(Get-Date -Format 'yyyy-MM-dd HH:mm') ALL FINISHED" | Tee-Object -FilePath $Log -Append
