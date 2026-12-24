# Re-run Phase 3 in an isolated worktree with versions frozen from the
# original environment by the version audit.
# Run from your original local robotsim checkout; source tags are untouched.
# Successful runs are exported to a sibling directory, then the temporary
# worktree is removed. On failure the worktree is intentionally retained.
param(
    [string]$Tag = 'v0.4-phase3',
    [string]$PythonPath = ''
)
$ErrorActionPreference = 'Stop'
$root = @(& git rev-parse --show-toplevel)[0]
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($root)) { throw 'Run from your local robotsim checkout.' }
$root = $root.Trim()
$versionsPath = Join-Path $root 'docs\results\phase3_reproduction.json'
$freezePath = Join-Path $root 'requirements-phase3.lock.txt'
if (-not (Test-Path -LiteralPath $versionsPath) -or -not (Test-Path -LiteralPath $freezePath)) {
    throw 'Run the version audit in the original environment first.'
}
$expected = (Get-Content -LiteralPath $versionsPath -Raw | ConvertFrom-Json).installed_versions
foreach ($key in @('python','torch','numpy','gymnasium','stable_baselines3')) {
    if ([string]::IsNullOrWhiteSpace($expected.$key)) { throw "Missing expected version: $key" }
}
$worktree = "$root-phase3-clean"
$export = "$root-phase3-results"
if ((Test-Path -LiteralPath $worktree) -or (Test-Path -LiteralPath $export)) {
    throw "Worktree or output already exists: $worktree ; $export . No directory was overwritten."
}
& git rev-parse --verify "refs/tags/$Tag"
if ($LASTEXITCODE -ne 0) { throw "Tag $Tag does not exist" }
& git worktree add --detach "$worktree" "$Tag"
if ($LASTEXITCODE -ne 0) { throw 'Failed to add worktree.' }
$completed = $false
Push-Location $worktree
try {
    # On clean status native git emits no output; never call .Trim() on $null.
    if (@(& git status --porcelain).Count -gt 0) { throw 'Worktree is not clean before training.' }
    if ($LASTEXITCODE -ne 0) { throw 'Could not inspect worktree status.' }

    if ($PythonPath) {
        & $PythonPath -m venv .venv
    } else {
        & py -3.12 -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python environment.' }
    $py = Join-Path $worktree '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $py)) { throw "Missing venv interpreter: $py" }

    & $py -m pip install -r "$freezePath" --extra-index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Pinned dependency installation failed. Inspect the lock file and package availability.' }

    # Verify the main versions BEFORE training, not merely after pip resolution.
    $probe = @'
import json, sys
import torch, numpy, gymnasium, stable_baselines3
print(json.dumps({
    'python': sys.version.split()[0],
    'torch': torch.__version__,
    'numpy': numpy.__version__,
    'gymnasium': gymnasium.__version__,
    'stable_baselines3': stable_baselines3.__version__,
}))
'@
    $raw = & $py -c $probe
    if ($LASTEXITCODE -ne 0) { throw 'Cannot probe installed packages.' }
    $actual = ($raw | Out-String).Trim() | ConvertFrom-Json
    foreach ($key in @('python','torch','numpy','gymnasium','stable_baselines3')) {
        if ($actual.$key -ne $expected.$key) {
            throw "Version mismatch ($key): expected $($expected.$key), installed $($actual.$key). Training not started."
        }
    }
    Write-Host 'Exact top-level version check passed.'

    # Build project without changing the frozen dependencies.
    & $py -m pip install --no-deps -e . --no-build-isolation
    if ($LASTEXITCODE -ne 0) { throw 'Native project package build failed.' }
    & $py -m pytest
    if ($LASTEXITCODE -ne 0) { throw 'Python tests failed.' }

    foreach ($seed in 0,1,2) {
        & $py scripts/train.py --seed $seed --name "ppo-s$seed"
        if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
        $metadata = Get-Content -LiteralPath "runs\ppo-s$seed\metadata.json" -Raw | ConvertFrom-Json
        if ($metadata.commit -match 'uncommitted|unknown') {
            throw "Seed $seed metadata indicates a dirty/unknown commit: $($metadata.commit)"
        }
    }

    & $py scripts/evaluate_baselines.py --output docs/results/phase3_baselines.md
    if ($LASTEXITCODE -ne 0) { throw 'Baseline evaluation failed.' }
    & $py scripts/collect_results.py --runs ppo-s0 ppo-s1 ppo-s2 --output docs/results/phase3_training.md --plot docs/results/phase3_learning_curve.png
    if ($LASTEXITCODE -ne 0) { throw 'Results collection failed.' }
    & $py scripts/render_episode.py --model runs/ppo-s0/final_model.zip --outcome success --output docs/results/phase3_episode.png
    if ($LASTEXITCODE -ne 0) { throw 'Success rendering failed.' }
    & $py scripts/render_episode.py --model runs/ppo-s0/final_model.zip --outcome collision --output docs/results/phase3_episode_collision.png
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Collision image not found within 50 tried seeds; retain original image or extend max-seeds.' }

    # Worktree stays out of original checkout; export outputs outside Git.
    New-Item -ItemType Directory -Path $export -ErrorAction Stop | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $export 'docs\results') | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $export 'runs') | Out-Null
    foreach ($name in @('phase3_baselines.md','phase3_training.md','phase3_learning_curve.png','phase3_episode.png','phase3_episode_collision.png')) {
        $source = Join-Path $worktree "docs\results\$name"
        if (Test-Path -LiteralPath $source) {
            Copy-Item -LiteralPath $source -Destination (Join-Path $export 'docs\results') -ErrorAction Stop
        }
    }
    foreach ($seed in 0,1,2) {
        $source = Join-Path $worktree "runs\ppo-s$seed"
        Copy-Item -LiteralPath $source -Destination (Join-Path $export 'runs') -Recurse -ErrorAction Stop
    }
    Copy-Item -LiteralPath $versionsPath -Destination $export -ErrorAction Stop
    Copy-Item -LiteralPath $freezePath -Destination $export -ErrorAction Stop
    $commit = @(& git rev-parse HEAD)[0].Trim()
    $manifest = [ordered]@{
        source_tag = $Tag
        source_commit = $commit
        installed_versions = $actual
        note = 'Rerun from clean tag, frozen local package versions. Compare with the record using scripts/check_reproduction.py.'
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [IO.File]::WriteAllText((Join-Path $export 'reproduction_manifest.json'), ($manifest | ConvertTo-Json -Depth 4), $utf8NoBom)

    Write-Host "Results exported to: $export"
    $completed = $true
} finally {
    Pop-Location
    if ($completed) {
        & git -C "$root" worktree remove --force "$worktree"
        if ($LASTEXITCODE -ne 0) { Write-Warning "Results exported, but worktree cleanup failed. Remove manually: $worktree" }
        else { Write-Host "Temporary worktree removed: $worktree" }
    } else {
        Write-Warning "The run did not complete. Worktree retained for diagnosis: $worktree"
    }
}
Write-Host "Compare with the recorded runs: python scripts/check_reproduction.py --check $export\runs\ppo-s"
