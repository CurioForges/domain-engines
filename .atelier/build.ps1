$ErrorActionPreference = 'Stop'
powershell -NoProfile -ExecutionPolicy Bypass -File .\repo\packaging\build.ps1 -Domain engines -OutDir stage -RepoRoot (Resolve-Path .\repo).Path
if ($LASTEXITCODE -ne 0) { throw 'engines build failed' }
# engines 域特有：组装 engine-root 与 runtime-site-packages
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force stage\engine-root | Out-Null
$runtimeRepo = Join-Path (Resolve-Path .\stage).Path '.runtime-repo'
$engineDst = Join-Path $runtimeRepo 'domains\engines'
New-Item -ItemType Directory -Force $engineDst | Out-Null
$exclude = @('.git', '.github', '.gitea', '.venv', 'packaging', 'tests', 'docs', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.atelier')
Get-ChildItem (Resolve-Path .\repo).Path -Force | Where-Object { $_.Name -notin $exclude } | ForEach-Object {
  Copy-Item $_.FullName (Join-Path $engineDst $_.Name) -Recurse -Force
}
repo\.venv\Scripts\python.exe repo\packaging\prepare_engine_runtime.py --repo-root $runtimeRepo --engine-root stage\engine-root
$envSrc = Join-Path $engineDst 'environments'
if (Test-Path $envSrc) {
  $envDst = Join-Path (Resolve-Path .\stage).Path 'engine-root\domains\engines\environments'
  Get-ChildItem $envSrc -Recurse -File |
    Where-Object { $_.Extension -notin '.py', '.pyc' } |
    ForEach-Object {
      $rel = $_.FullName.Substring($envSrc.Length).TrimStart('\')
      $target = Join-Path $envDst $rel
      New-Item -ItemType Directory -Force (Split-Path -Parent $target) | Out-Null
      Copy-Item $_.FullName $target -Force
    }
}
if (Test-Path repo\.venv\Scripts\uv.exe) { Copy-Item repo\.venv\Scripts\uv.exe stage\engine-root\uv.exe -Force }
New-Item -ItemType Directory -Force stage\engine-root\sdk | Out-Null
Copy-Item repo\sdk\atelier_sdk-*.whl stage\engine-root\sdk -Force -ErrorAction SilentlyContinue
if (Test-Path repo\packaging\requirements-windows.txt) {
  repo\.venv\Scripts\python.exe -m pip install --no-compile --target stage\runtime-site-packages -r repo\packaging\requirements-windows.txt
}
"engine-root ready"
