# Use the existing analysis environment without activating it manually.
$ErrorActionPreference = 'Stop'
$notebookRoot = Split-Path -Parent $PSScriptRoot
$analysisProject = Split-Path -Parent $notebookRoot
$taskPython = $env:COPS_LOCAL_PYTHON
if (-not $taskPython) {
    $taskPython = Join-Path $analysisProject '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $taskPython -PathType Leaf)) {
    throw 'Analysis Python not found. Set COPS_LOCAL_PYTHON to the Python executable in your analysis environment.'
}
Push-Location -LiteralPath $notebookRoot
try {
    & $taskPython -B -m vl2_batch @args
    $taskExit = $LASTEXITCODE
}
finally { Pop-Location }
exit $taskExit
