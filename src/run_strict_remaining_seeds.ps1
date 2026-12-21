$ErrorActionPreference = "Stop"

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $root ".venv-cuda\Scripts\python.exe"
$script = Join-Path $root "src\run_dart_strict_label_free.py"
$resultRoot = Join-Path $root "results\strict_label_free_gpu"
$seeds = 11, 23, 37, 53, 67, 79, 89, 101, 113
$batchLog = Join-Path $resultRoot "remaining_seeds_batch.log"

New-Item -ItemType Directory -Force -Path $resultRoot | Out-Null

foreach ($seed in $seeds) {
    $output = Join-Path $resultRoot "seed$seed"
    $decision = Join-Path $output "decision.json"
    $manifest = Join-Path $output "manifest.json"
    $metrics = Join-Path $output "run_metrics.csv"

    if ((Test-Path $decision) -and (Test-Path $manifest) -and (Test-Path $metrics)) {
        "$(Get-Date -Format o) seed=$seed status=SKIPPED_COMPLETE" | Add-Content $batchLog
        continue
    }

    New-Item -ItemType Directory -Force -Path $output | Out-Null
    "$(Get-Date -Format o) seed=$seed status=STARTED" | Add-Content $batchLog
    & $python $script --seed $seed --output $output --device cuda `
        1> (Join-Path $output "stdout.log") `
        2> (Join-Path $output "stderr.log")
    if ($LASTEXITCODE -ne 0) {
        "$(Get-Date -Format o) seed=$seed status=FAILED exit=$LASTEXITCODE" | Add-Content $batchLog
        exit $LASTEXITCODE
    }
    "$(Get-Date -Format o) seed=$seed status=COMPLETED" | Add-Content $batchLog
}

"$(Get-Date -Format o) batch_status=COMPLETED" | Add-Content $batchLog
