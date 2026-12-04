$ErrorActionPreference = 'Stop'
python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
& .\.venv\Scripts\python -m pip install -r requirements-cpu.txt
if ($LASTEXITCODE -ne 0) { throw 'CPU package installation failed' }
& .\.venv\Scripts\python -m pip install -e . --no-build-isolation
if ($LASTEXITCODE -ne 0) { throw 'Project installation failed' }
& .\.venv\Scripts\python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
