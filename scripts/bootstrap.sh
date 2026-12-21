#!/usr/bin/env bash
set -euo pipefail
export HYPERFRAMES_TELEMETRY=0
cd "$(dirname "$0")/.."
if ! command -v uv >/dev/null; then
  python3 -m venv .uv-cache/bootstrap
  .uv-cache/bootstrap/bin/python -m pip install --disable-pip-version-check uv
  export PATH="$PWD/.uv-cache/bootstrap/bin:$PATH"
fi
sync_args=(sync)
if [[ -f uv.lock ]]; then sync_args+=(--locked); fi
if ! command -v npm >/dev/null || ! command -v node >/dev/null ||
   ! node -e 'const [m,n] = process.versions.node.split(".").map(Number); process.exit(Number(m<22 || (m===22 && n<19)))'; then
  sync_args+=(--group node)
fi
uv "${sync_args[@]}"
export PATH="$PWD/.venv/bin:$PATH"
node scripts/install-node.cjs npm
if [[ "$(uname -s)" == Linux ]]; then
  npm run install:browser -- --with-deps
else
  npm run install:browser
fi
if [[ ! -e .env ]]; then cp .env.example .env; fi
uv run --no-sync osvf validate
uv run --no-sync osvf doctor --strict
