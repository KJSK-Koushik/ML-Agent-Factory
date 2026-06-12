param(
  [int]$BackendBasePort = 8100,
  [int]$FrontendPort = 3100,
  [int]$HealthWaitSeconds = 120,
  [switch]$Restart
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root "backend"
$Frontend = Join-Path $Root "frontend"
$RuntimeDir = Join-Path $Root "runtime"
$LogDir = Join-Path $RuntimeDir "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Always use the project venv. A bare `python` resolves to whatever is on PATH,
# which has previously launched the services in an unrelated environment.
$VenvPython = Join-Path $Backend ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
  Write-Error ("Backend virtualenv not found at $VenvPython. Create it first:`n" +
    "  cd backend`n  py -3.11 -m venv .venv`n  .venv\Scripts\python -m pip install -r requirements.txt")
  exit 1
}

$Services = @(
  @{Name='orchestrator'; Module='services.orchestrator.main:app'; Port=$BackendBasePort},
  @{Name='data_processing'; Module='services.data_processing.main:app'; Port=$BackendBasePort + 1},
  @{Name='feature_engineering'; Module='services.feature_engineering.main:app'; Port=$BackendBasePort + 2},
  @{Name='supervised_training'; Module='services.supervised_training.main:app'; Port=$BackendBasePort + 3},
  @{Name='unsupervised_training'; Module='services.unsupervised_training.main:app'; Port=$BackendBasePort + 4},
  @{Name='evaluation'; Module='services.evaluation.main:app'; Port=$BackendBasePort + 5},
  @{Name='nlp'; Module='services.nlp.main:app'; Port=$BackendBasePort + 6}
)

$env:ML_FACTORY_ORCHESTRATOR_URL = "http://localhost:$BackendBasePort"
$env:ML_FACTORY_DATA_PROCESSING_URL = "http://localhost:$($BackendBasePort + 1)"
$env:ML_FACTORY_FEATURE_ENGINEERING_URL = "http://localhost:$($BackendBasePort + 2)"
$env:ML_FACTORY_SUPERVISED_TRAINING_URL = "http://localhost:$($BackendBasePort + 3)"
$env:ML_FACTORY_UNSUPERVISED_TRAINING_URL = "http://localhost:$($BackendBasePort + 4)"
$env:ML_FACTORY_EVALUATION_URL = "http://localhost:$($BackendBasePort + 5)"
$env:ML_FACTORY_NLP_URL = "http://localhost:$($BackendBasePort + 6)"
$env:VITE_API_URL = $env:ML_FACTORY_ORCHESTRATOR_URL

if ($Restart) {
  $Ports = @($FrontendPort) + ($Services | ForEach-Object { $_.Port })
  foreach ($Port in $Ports) {
    Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue |
      Where-Object { $_.State -eq "Listen" } |
      Select-Object -ExpandProperty OwningProcess -Unique |
      ForEach-Object {
        Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue
      }
  }
  Start-Sleep -Seconds 2
}

foreach ($Service in $Services) {
  $Listening = Get-NetTCPConnection -LocalPort $Service.Port -ErrorAction SilentlyContinue | Where-Object { $_.State -eq "Listen" }
  if (-not $Listening) {
    Start-Process -FilePath $VenvPython `
      -ArgumentList @("-m", "uvicorn", $Service.Module, "--host", "0.0.0.0", "--port", "$($Service.Port)") `
      -WorkingDirectory $Backend `
      -RedirectStandardOutput (Join-Path $LogDir "$($Service.Name).out.log") `
      -RedirectStandardError (Join-Path $LogDir "$($Service.Name).err.log") `
      -WindowStyle Hidden
  }
}

$FrontendListening = Get-NetTCPConnection -LocalPort $FrontendPort -ErrorAction SilentlyContinue | Where-Object { $_.State -eq "Listen" }
if (-not $FrontendListening) {
  $ViteBin = Join-Path $Frontend "node_modules\vite\bin\vite.js"
  Start-Process -FilePath node `
    -ArgumentList @($ViteBin, "--host", "0.0.0.0", "--port", "$FrontendPort", "--strictPort") `
    -WorkingDirectory $Frontend `
    -RedirectStandardOutput (Join-Path $LogDir "frontend.out.log") `
    -RedirectStandardError (Join-Path $LogDir "frontend.err.log") `
    -WindowStyle Hidden
}

$Deadline = (Get-Date).AddSeconds($HealthWaitSeconds)
do {
  $Healthy = 0
  foreach ($Service in $Services) {
    try {
      $null = Invoke-RestMethod "http://localhost:$($Service.Port)/health" -TimeoutSec 3
      $Healthy++
    } catch {
      Start-Sleep -Seconds 1
    }
  }
} while ($Healthy -lt $Services.Count -and (Get-Date) -lt $Deadline)

foreach ($Service in $Services) {
  try {
    $Health = Invoke-RestMethod "http://localhost:$($Service.Port)/health" -TimeoutSec 5
    Write-Host "$($Service.Port) $($Health.service) $($Health.status)"
  } catch {
    Write-Host "$($Service.Port) ERROR $($_.Exception.Message)"
  }
}

Write-Host "UI http://localhost:$FrontendPort"
