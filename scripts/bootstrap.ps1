$ErrorActionPreference = 'Stop'
$env:HYPERFRAMES_TELEMETRY = '0'
function Invoke-FactoryCommand {
    param([string]$Program, [Parameter(ValueFromRemainingArguments)] [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)" }
}
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Invoke-FactoryCommand python -m venv .uv-cache/bootstrap
        Invoke-FactoryCommand .uv-cache/bootstrap/Scripts/python.exe -m pip install --disable-pip-version-check uv
        $env:Path = (Resolve-Path .uv-cache/bootstrap/Scripts).Path + ';' + $env:Path
    }
    $syncArgs = @('sync')
    if (Test-Path uv.lock) { $syncArgs += '--locked' }
    $npm = 'npm.cmd'
    if (-not (Get-Command node -ErrorAction SilentlyContinue) -or
        -not (Get-Command npm.cmd -ErrorAction SilentlyContinue) -or
        [version]((& node --version).TrimStart('v')) -lt [version]'22.19.0') {
        $syncArgs += @('--group','node')
        $npm = 'npm.exe'
    }
    Invoke-FactoryCommand uv @syncArgs
    $env:Path = (Resolve-Path .venv/Scripts).Path + ';' + $env:Path
    Invoke-FactoryCommand node scripts/install-node.cjs $npm
    Invoke-FactoryCommand $npm run install:browser
    if (-not (Test-Path .env)) { Copy-Item .env.example .env }
    Invoke-FactoryCommand uv run --no-sync osvf validate
    Invoke-FactoryCommand uv run --no-sync osvf doctor --strict
} finally {
    Pop-Location
}
