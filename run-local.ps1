$ErrorActionPreference = "Stop"

function Find-SupportedPython {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        $installedVersions = & $launcher.Source -0p 2>$null
        if ($LASTEXITCODE -eq 0) {
            foreach ($version in @("3.12", "3.11", "3.10")) {
                foreach ($line in $installedVersions) {
                    if ($line -match "^\s*-V:$([regex]::Escape($version))(?:\[[^\]]+\])?\s+(?:\*\s+)?(?<path>.+\.exe)\s*$") {
                        $candidate = $matches.path.Trim()
                        if (Test-Path $candidate) {
                            return $candidate
                        }
                    }
                }
            }
        }
    }

    foreach ($name in @("python3.12", "python3.11", "python3.10", "python")) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if (-not $command) {
            continue
        }

        $version = & $command.Source -c "import sys; print('%d.%d' % (sys.version_info[0], sys.version_info[1]))" 2>$null
        if ($LASTEXITCODE -eq 0 -and $version) {
            $parts = $version.Trim().Split(".")
            if ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 10 -and [int]$parts[1] -le 12) {
                return $command.Source
            }
        }
    }
}

function Test-ApiReady {
    $request = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:7860/health")
    $request.Timeout = 3000
    try {
        $response = $request.GetResponse()
        $response.Close()
        return $true
    } catch [System.Net.WebException] {
        if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 503) {
            return $false
        }
        if ($_.Exception.Status -in @(
            [System.Net.WebExceptionStatus]::ConnectFailure,
            [System.Net.WebExceptionStatus]::ConnectionClosed,
            [System.Net.WebExceptionStatus]::ReceiveFailure,
            [System.Net.WebExceptionStatus]::Timeout
        )) {
            return $false
        }
        throw
    }
}

$root = $PSScriptRoot
$backend = Join-Path $root "backend\space"
$frontend = Join-Path $root "frontend"
$python = Find-SupportedPython
if (-not $python) {
    throw "Python 3.10, 3.11, or 3.12 is required. Install Python 3.12 from https://www.python.org/downloads/ and rerun this script."
}

$nodeCommand = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCommand) {
    throw "Node.js 20 or newer is required. Install it from https://nodejs.org/ and rerun this script."
}
$nodeVersionText = (& $nodeCommand.Source --version).Trim().TrimStart("v")
$nodeVersion = [version]$nodeVersionText
if ($nodeVersion.Major -lt 20) {
    throw "Node.js 20 or newer is required; found $nodeVersionText. Update Node.js from https://nodejs.org/."
}

$venv = Join-Path $backend ".venv"
$venvPython = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Creating the project's Python environment..."
    & $python -m venv $venv
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the Python environment."
    }
}

$pythonVersion = (& $venvPython -c "import sys; print('%d.%d' % (sys.version_info[0], sys.version_info[1]))").Trim()
if ($pythonVersion -notin @("3.10", "3.11", "3.12")) {
    throw "The existing backend environment uses Python $pythonVersion. Remove backend\space\.venv and rerun with Python 3.10-3.12 installed."
}

$requirements = Join-Path $backend "requirements.txt"
$requirementsHash = (Get-FileHash $requirements -Algorithm SHA256).Hash
$pythonMarker = Join-Path $venv ".sightline-requirements"
$expectedPythonMarker = "$pythonVersion|$requirementsHash"
if (-not (Test-Path $pythonMarker) -or (Get-Content $pythonMarker -Raw).Trim() -ne $expectedPythonMarker) {
    Write-Host "Installing backend packages and CPU-only PyTorch. This can take a while..."
    & $venvPython -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) {
        throw "CPU PyTorch installation failed."
    }
    & $venvPython -m pip install -r $requirements
    if ($LASTEXITCODE -ne 0) {
        throw "Backend package installation failed."
    }
    Set-Content -Path $pythonMarker -Value $expectedPythonMarker -NoNewline
}

$npmCommand = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npmCommand) {
    $npmCommand = Get-Command npm -ErrorAction SilentlyContinue
}
if (-not $npmCommand) {
    throw "npm was not found. Reinstall Node.js 20 or newer from https://nodejs.org/."
}

$lockFile = Join-Path $frontend "package-lock.json"
$lockHash = (Get-FileHash $lockFile -Algorithm SHA256).Hash
$nodeMarker = Join-Path $frontend "node_modules\.sightline-lock-hash"
if (-not (Test-Path $nodeMarker) -or (Get-Content $nodeMarker -Raw).Trim() -ne $lockHash) {
    Write-Host "Installing frontend packages..."
    Push-Location $frontend
    try {
        & $npmCommand.Source ci
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend package installation failed."
        }
    } finally {
        Pop-Location
    }
    Set-Content -Path $nodeMarker -Value $lockHash -NoNewline
}

$apiProcess = $null
$frontendProcess = $null
try {
    if (Test-ApiReady) {
        throw "Sightline is already running on port 7860. Stop the previous run-local.bat session before starting it again."
    }

    Write-Host "Starting the API and loading all four vision models. The first run may take several minutes."
    $apiProcess = Start-Process -FilePath $venvPython `
        -ArgumentList @("-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "7860") `
        -WorkingDirectory $backend -PassThru

    $ready = $false
    for ($attempt = 0; $attempt -lt 240; $attempt++) {
        if ($apiProcess.HasExited) {
            throw "The API stopped during startup. Check the API window for its error."
        }
        if (Test-ApiReady) {
            $ready = $true
            break
        }
        if ($attempt % 12 -eq 0) {
            Write-Host "Still loading models..."
        }
        Start-Sleep -Seconds 5
    }
    if (-not $ready) {
        throw "The models did not finish loading within 20 minutes. Check the API window and internet connection."
    }

    $viteEntry = Join-Path $frontend "node_modules\vite\bin\vite.js"
    $viteArguments = '"{0}" --host 127.0.0.1 --port 5173 --strictPort' -f $viteEntry
    $frontendProcess = Start-Process -FilePath $nodeCommand.Source `
        -ArgumentList $viteArguments -WorkingDirectory $frontend -PassThru
    Start-Sleep -Seconds 2
    if ($frontendProcess.HasExited) {
        throw "The frontend stopped during startup. Check the frontend window for its error."
    }

    Start-Process "http://127.0.0.1:5173"
    Write-Host "Sightline is ready at http://127.0.0.1:5173"
    Read-Host "Press Enter here to stop Sightline"
} finally {
    foreach ($process in @($frontendProcess, $apiProcess)) {
        if ($process -and -not $process.HasExited) {
            Stop-Process -Id $process.Id
        }
    }
}
