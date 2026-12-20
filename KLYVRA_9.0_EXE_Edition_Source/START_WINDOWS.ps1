param([switch]$Elevated)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:Path = $PSScriptRoot + ';' + $env:Path
function Download-Retry($url, $target) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    for ($i=1; $i -le 3; $i++) {
        try { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $target -TimeoutSec 1800; return }
        catch { Write-Warning "Download attempt $i failed: $_"; Remove-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue; if ($i -eq 3) { throw }; Start-Sleep -Seconds (5*$i) }
    }
}
function Test-Python($path) {
    if (!$path -or !(Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
    & $path -c 'import sys,struct,tkinter,venv; sys.exit(0 if sys.version_info[:2]==(3,12) and struct.calcsize(chr(80))==8 else 1)' 2>$null
    return ($LASTEXITCODE -eq 0)
}
function Find-Python($preferred) {
    $paths = @($preferred)
    foreach ($key in @('HKCU:\Software\Python\PythonCore\3.12\InstallPath','HKLM:\Software\Python\PythonCore\3.12\InstallPath')) {
        if (Test-Path $key) { $paths += (Join-Path (Get-Item $key).GetValue('') 'python.exe') }
    }
    $paths += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe')
    $paths += (Join-Path $env:ProgramFiles 'Python312\python.exe')
    if (Get-Command py.exe -ErrorAction SilentlyContinue) { $paths += (& py.exe -3.12 -c 'import sys; print(sys.executable)' 2>$null) }
    foreach ($path in $paths) { if (Test-Python $path) { return $path } }
    return $null
}
try {
    Set-Location -LiteralPath $PSScriptRoot
    if (!(Test-Path 'D:\')) { throw 'Drive D: is missing. Connect or create drive D: first.' }
    $configDir = Join-Path $env:LOCALAPPDATA 'KLYVRA'
    $config = Join-Path $configDir 'runtime-path.txt'
    function Test-RuntimeFolder([string]$candidate) {
        if (!$candidate) { return $null }
        try {
            $candidate = [IO.Path]::GetFullPath($candidate)
            if ([IO.Path]::GetPathRoot($candidate) -ne 'D:\' -or $candidate -eq 'D:\') { return $null }
            New-Item -ItemType Directory -Force -Path $candidate | Out-Null
            foreach ($sub in @('', 'Temp','Models','PipCache','HFCache','Browsers','TorchCache','U2Net','Ollama','LoRA','Diagnostics')) {
                $dir = if ($sub) { Join-Path $candidate $sub } else { $candidate }
                New-Item -ItemType Directory -Force -Path $dir | Out-Null
                $probe = Join-Path $dir ('.klyvra-probe-' + [guid]::NewGuid())
                [IO.File]::WriteAllText($probe, 'test')
                Remove-Item -LiteralPath $probe -Force
            }
            return $candidate
        } catch { Write-Warning "Cannot write to $candidate : $_"; return $null }
    }
    Add-Type -AssemblyName System.Windows.Forms
    $saved = if (Test-Path -LiteralPath $config) { (Get-Content -LiteralPath $config -Raw).Trim() } else { $null }
    $root = $null
    foreach ($candidate in @($saved, 'D:\KLYVRA_Runtime', (Join-Path $PSScriptRoot 'KLYVRA_Runtime'), (Join-Path 'D:\' ('KLYVRA_' + $env:USERNAME)))) {
        $root = Test-RuntimeFolder $candidate
        if ($root) { break }
    }
    while (!$root) {
        $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
        $dialog.Description = 'Select a writable folder on D: for KLYVRA runtime. A KLYVRA_Runtime subfolder will be created.'
        $dialog.SelectedPath = 'D:\'
        $dialog.ShowNewFolderButton = $true
        $result = $dialog.ShowDialog()
        if ($result -eq [System.Windows.Forms.DialogResult]::OK) {
            $selected = $dialog.SelectedPath
            $dialog.Dispose()
            $root = Test-RuntimeFolder (Join-Path $selected 'KLYVRA_Runtime')
            if ($root) { break }
        } else { $dialog.Dispose() }
        if (!$Elevated) {
            $answer = [System.Windows.Forms.MessageBox]::Show('No writable folder selected. Request administrator access and retry? Choose No to select another folder, Cancel to exit.', 'KLYVRA setup', 'YesNoCancel', 'Warning')
            if ($answer -eq 'Yes') {
                try {
                    $args = '-NoProfile -STA -ExecutionPolicy Bypass -File "' + $PSCommandPath + '" -Elevated'
                    $child = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -ArgumentList $args -Verb RunAs -Wait -PassThru
                    exit $child.ExitCode
                } catch { Write-Warning "Administrator request failed or was cancelled: $_" }
            } elseif ($answer -eq 'Cancel') { throw 'Setup cancelled.' }
        } else {
            $answer = [System.Windows.Forms.MessageBox]::Show('Folder is not writable. Select another folder on D:?', 'KLYVRA setup', 'RetryCancel', 'Warning')
            if ($answer -ne 'Retry') { throw 'Setup cancelled.' }
        }
    }
    try {
        New-Item -ItemType Directory -Force -Path $configDir | Out-Null
        Set-Content -LiteralPath $config -Value $root -Encoding UTF8
    } catch { Write-Warning "Could not save runtime path: $_" }
    $drive = Get-PSDrive -Name D
    $runtime = Join-Path $root 'Python312'
    $fresh = !(Test-Path (Join-Path $root 'setup.complete'))
    if ($fresh -and $drive.Free -lt 40GB) { throw 'Drive D: needs at least 40 GB free for initial setup.' }
    if ($drive.Free -lt 2GB) { throw 'Drive D: needs at least 2 GB free.' }
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    foreach ($name in @('Temp','Models','PipCache','HFCache','Browsers','TorchCache','U2Net','Ollama','LoRA','Diagnostics')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $root $name) | Out-Null
    }
    Start-Transcript -Path (Join-Path $root 'install.log') -Append | Out-Null
    $env:TEMP = $env:TMP = Join-Path $root 'Temp'
    $env:PIP_CACHE_DIR = Join-Path $root 'PipCache'
    $env:HF_HOME = Join-Path $root 'HFCache'
    $env:KLYVRA_TRAINING_DIR = Join-Path $root 'LoRA'
    $env:KLYVRA_DIAGNOSTICS_DIR = Join-Path $root 'Diagnostics'
    $env:TORCH_HOME = Join-Path $root 'TorchCache'
    $env:U2NET_HOME = Join-Path $root 'U2Net'
    $env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $root 'Browsers'
    $env:OLLAMA_MODELS = Join-Path $root 'Models'
    [Environment]::SetEnvironmentVariable('OLLAMA_MODELS', $env:OLLAMA_MODELS, 'User')
    $env:KLYVRA_OLLAMA = Join-Path $root 'Ollama\ollama.exe'
    $env:Path = (Join-Path $root 'Ollama') + ';' + $env:Path
    Write-Host "Runtime and model storage: $root"
    $python = Join-Path $runtime 'python.exe'
    $venv = Join-Path $root 'venv'
    $vp = Join-Path $venv 'Scripts\python.exe'
    $python = Find-Python $python
    if (!$python) {
        Write-Host 'Preparing Python runtime (first launch only)...'
        $installer = Join-Path $env:TEMP ('klyvra-python-' + [guid]::NewGuid() + '.exe')
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Download-Retry 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' $installer
            $sig = Get-AuthenticodeSignature -FilePath $installer
            if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') { throw 'Python installer signature verification failed.' }
            $installArgs = '/quiet /log "' + (Join-Path $root 'python-install.log') + '"  InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0 Include_pip=1 Include_tcltk=1 Shortcuts=0 AssociateFiles=0 TargetDir="' + $runtime + '"'
            $p = Start-Process -FilePath $installer -ArgumentList $installArgs -Wait -PassThru
            if ($p.ExitCode -notin @(0,3010)) { throw "Python setup failed: $($p.ExitCode)" }
        } finally { Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue }
    }
    $python = Find-Python (Join-Path $runtime 'python.exe')
    if (!$python) { throw "Python 3.12 not found after setup. See $root\python-install.log." }
    Write-Host "Using Python: $python"
    if (!(Test-Python $vp)) {
        if (Test-Path $venv) { Remove-Item -LiteralPath $venv -Recurse -Force }
        & $python -m venv $venv
        if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
    }
    $req = Join-Path $PSScriptRoot 'requirements.txt'
    $reqHash = (Get-FileHash $req -Algorithm SHA256).Hash
    $depStamp = Join-Path $root 'requirements.sha256'
    $oldHash = if (Test-Path $depStamp) { (Get-Content $depStamp -Raw).Trim() } else { '' }
    & $vp -c 'import torch, diffusers, transformers, accelerate, peft, PIL, tkinter, cv2, rembg, playwright'
    $importsOk = ($LASTEXITCODE -eq 0)
    if (!$importsOk -or $oldHash -ne $reqHash) {
        Write-Host 'Installing local AI dependencies (several GB)...'
        $gpu = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        $index = 'https://download.pytorch.org/whl/cpu'
        if ($gpu) { $index = 'https://download.pytorch.org/whl/cu124' }
        & $vp -m pip install --retries 5 --timeout 120 torch==2.6.0 --index-url $index
        if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
        & $vp -m pip install --retries 5 --timeout 120 -r (Join-Path $PSScriptRoot 'requirements.txt')
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
        & $vp -m pip check
        if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
        Set-Content -LiteralPath $depStamp -Value $reqHash -Encoding ASCII
    }
    & $vp -c 'from playwright.sync_api import sync_playwright; p=sync_playwright().start(); b=p.chromium.launch(); b.close(); p.stop()'
    if ($LASTEXITCODE -ne 0) {
        & $vp -m playwright install chromium
        if ($LASTEXITCODE -ne 0) { throw 'Chromium installation failed.' }
    }
    if (!(Get-Command node -ErrorAction SilentlyContinue)) { Write-Warning 'Install Node.js LTS from nodejs.org before game development.' }
    # Portable official Windows distribution avoids the GUI installer exit code 5.
    if (!(Test-Path $env:KLYVRA_OLLAMA)) {
        Write-Host 'Downloading official Ollama Windows ZIP to D: ...'
        $archive = Join-Path $env:TEMP 'ollama-windows-amd64.zip'
        $stage = Join-Path $env:TEMP ('ollama-' + [guid]::NewGuid())
        try {
            Download-Retry 'https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip' $archive
            Expand-Archive -LiteralPath $archive -DestinationPath $stage -Force
            $exe = Get-ChildItem -LiteralPath $stage -Filter ollama.exe -Recurse | Select-Object -First 1
            if (!$exe) { throw 'Ollama executable missing in downloaded ZIP.' }
            Copy-Item -Path (Join-Path $exe.Directory.FullName '*') -Destination (Join-Path $root 'Ollama') -Recurse -Force
        } finally {
            Remove-Item -LiteralPath $archive,$stage -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    & $env:KLYVRA_OLLAMA --version
    if ($LASTEXITCODE -ne 0) { throw 'Portable Ollama failed to run.' }
    # Do not silently reuse a server started with an old model directory.
    if (Get-NetTCPConnection -LocalPort 11434 -State Listen -ErrorAction SilentlyContinue) {
        Write-Warning 'Ollama is already running. Quit Ollama from the system tray (or stop its server), then run KLYVRA again to use D: models.'
    }
    New-Item -ItemType File -Path (Join-Path $root 'setup.complete') -Force | Out-Null
    # Create or refresh the desktop shortcut after successful setup.
    try {
        $desktop = [Environment]::GetFolderPath('DesktopDirectory')
        $shell = New-Object -ComObject WScript.Shell
        $link = $shell.CreateShortcut((Join-Path $desktop 'KLYVRA.lnk'))
        $link.TargetPath = Join-Path $PSScriptRoot 'KLYVRA.exe'
        if (!(Test-Path $link.TargetPath)) { $link.TargetPath = Join-Path $PSScriptRoot 'KLYVRA.bat' }
        $link.WorkingDirectory = $PSScriptRoot
        $link.Description = 'KLYVRA 10.4 - local game development agent'
        $link.IconLocation = (Join-Path $venv 'Scripts\pythonw.exe') + ',0'
        $link.Save()
    } catch { Write-Warning "Desktop shortcut could not be created: $_" }
    Start-Process -FilePath (Join-Path $venv 'Scripts\pythonw.exe') -ArgumentList ('"' + (Join-Path $PSScriptRoot 'simple.py') + '"') -WorkingDirectory $PSScriptRoot
    Stop-Transcript -ErrorAction SilentlyContinue | Out-Null
    exit 0
} catch {
    Write-Host $_ -ForegroundColor Red
    Read-Host "Press Enter to close"
    try { Stop-Transcript | Out-Null } catch {}
    exit 1
}
