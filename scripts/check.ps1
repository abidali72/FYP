$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "_common.ps1")

$RepoRoot = Get-RepoRoot
$BackendDir = Join-Path $RepoRoot "backend"
$VenvDir = Get-BackendVenvDir -RepoRoot $RepoRoot
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Backend virtual environment not found at $VenvDir. Run scripts/setup.ps1 first."
}

Write-Host "=== Python Ruff Format Check ==="
& $VenvPython -m ruff format --check --config (Join-Path $BackendDir "pyproject.toml") `
    (Join-Path $RepoRoot "backend\app") `
    (Join-Path $RepoRoot "backend\tests") `
    (Join-Path $RepoRoot "shared") `
    (Join-Path $RepoRoot "ai") `
    (Join-Path $RepoRoot "tests") `
    (Join-Path $RepoRoot "scripts")
if ($LASTEXITCODE -ne 0) { throw "Ruff format check failed" }

Write-Host "=== Python Ruff Lint Check ==="
& $VenvPython -m ruff check --config (Join-Path $BackendDir "pyproject.toml") `
    (Join-Path $RepoRoot "backend\app") `
    (Join-Path $RepoRoot "backend\tests") `
    (Join-Path $RepoRoot "shared") `
    (Join-Path $RepoRoot "ai") `
    (Join-Path $RepoRoot "tests") `
    (Join-Path $RepoRoot "scripts")
if ($LASTEXITCODE -ne 0) { throw "Ruff lint check failed" }

Write-Host "=== Backend & Shared Pytest ==="
Push-Location $BackendDir
try {
    & $VenvPython -m pytest
    if ($LASTEXITCODE -ne 0) { throw "Pytest failed" }
} finally {
    Pop-Location
}

Write-Host "=== Frontend Checks (Format, Lint, Typecheck, Build, Test) ==="
$FrontendWorkDir = Sync-FrontendToWorkDir -RepoRoot $RepoRoot
Push-Location $FrontendWorkDir
try {
    & npm run format:check
    if ($LASTEXITCODE -ne 0) { throw "Prettier check failed" }
    & npm run lint
    if ($LASTEXITCODE -ne 0) { throw "ESLint failed" }
    & npm run typecheck
    if ($LASTEXITCODE -ne 0) { throw "TypeScript check failed" }
    & npm run build
    if ($LASTEXITCODE -ne 0) { throw "Vite build failed" }
    & npm run test
    if ($LASTEXITCODE -ne 0) { throw "Vitest failed" }
} finally {
    Pop-Location
}

Write-Host "All checks passed."
