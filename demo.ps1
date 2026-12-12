# One-command demo: builds every binary, runs it, writes fresh logs to docs/goal/run-output/.
# Optional: -Weights <lm_head.f32> and -Gguf <model.gguf> enable the real-weights and
# llama.cpp baselines. Requires gcc on PATH (MinGW-w64 tested).
param(
    [string]$Weights = "",
    [string]$Gguf = "",
    [int]$LlamaTokens = 64
)
$ErrorActionPreference = "Stop"
$Out = Join-Path $PSScriptRoot "docs\goal\run-output"
New-Item -ItemType Directory -Force $Out | Out-Null
$CFLAGS = "-O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror"

function Build-Run($name, $src, $std, $args_, $log) {
    $exe = Join-Path $Out "$name.exe"
    Write-Host "== $name"
    & gcc @($CFLAGS.Split(" ")) "-std=$std" $src -lm -o $exe
    if ($LASTEXITCODE -ne 0) { throw "build failed: $src" }
    & $exe @args_ 2>&1 | Tee-Object -FilePath (Join-Path $Out $log)
    if ($LASTEXITCODE -ne 0) { throw "run failed: $name (exit $LASTEXITCODE)" }
}

# quick (CI configuration) and the consolidated full run
Build-Run "omega_complete" "xeno_omega_complete.c" "c11" @("--quick") "omega_complete-quick.log"
Build-Run "omega"          "xeno_omega.c"          "c99" @()          "omega.log"
Build-Run "foulek"         "xeno_foulek.c"        "c99" @()          "foulek.log"
Build-Run "verify"         "xeno_verify.c"        "c99" @()          "verify.log"
Build-Run "spectral"       "xeno_spectral_lmhead.c" "c99" @()        "spectral.log"
Build-Run "dinkelbach"     "xeno_macro_dinkelbach_1m.c" "c99" @()    "dinkelbach.log"

if ($Weights -ne "") {
    Build-Run "verify_w"   "xeno_verify.c"         "c99" @("--weights", $Weights)              "verify-weights.log"
    Build-Run "gemv"       "xeno_gemv_bench.c"     "c99" @("--weights", $Weights, "151936", "896") "gemv-weights.log"
    Build-Run "spectral_w" "xeno_spectral_lmhead.c" "c99" @("--weights", $Weights, "151936", "896") "spectral-weights.log"
} else {
    Write-Host "skipped real-weight runs (-Weights not given)"
}

if ($Gguf -ne "") {
    Write-Host "== llama.cpp baseline"
    & llama-cli -m $Gguf -p "Write a short C function that computes x*2+1." -n $LlamaTokens -t 4 --temp 0 -no-cnv 2>&1 |
        Tee-Object -FilePath (Join-Path $Out "llama-q4.log") | Select-String "eval time|tokens per second"
} else {
    Write-Host "skipped llama.cpp baseline (-Gguf not given)"
}

Write-Host "logs written to $Out"
