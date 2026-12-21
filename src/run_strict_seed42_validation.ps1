$ErrorActionPreference = "Stop"

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $root ".venv-cuda\Scripts\python.exe"
$script = Join-Path $root "src\run_dart_strict_label_free.py"
$output = Join-Path $root "results\strict_label_free_gpu\seed42"

New-Item -ItemType Directory -Force -Path $output | Out-Null
& $python $script --seed 42 --output $output --device cuda `
    1> (Join-Path $output "stdout.log") `
    2> (Join-Path $output "stderr.log")
exit $LASTEXITCODE
