$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Check($code) { if ($code -ne 0) { throw "Build command failed: $code" } }
python -m pip install pyinstaller==6.12.0
Check $LASTEXITCODE
python -m PyInstaller --clean --noconfirm packaging/KLYVRA.spec
Check $LASTEXITCODE
New-Item -ItemType Directory -Force payload | Out-Null
Copy-Item dist/KLYVRA.exe payload/
Get-ChildItem *.py | Where-Object { $_.Name -notlike "test_*" } | Copy-Item -Destination payload/
Copy-Item requirements.txt,START_WINDOWS.ps1,README_FINAL_UA.txt payload/
Copy-Item game payload/ -Recurse -Force
Copy-Item (Get-Command node.exe).Source payload/node.exe
$p = Start-Process -FilePath (Resolve-Path payload/KLYVRA.exe) -ArgumentList '--self-test' -Wait -PassThru
Check $p.ExitCode
$iscc = Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6/ISCC.exe'
& $iscc packaging/KLYVRA.iss
Check $LASTEXITCODE
$setup = (Get-ChildItem release/*Setup*x64.exe | Select-Object -First 1).FullName
if ($env:RUNNER_TEMP) {
    $smoke = Join-Path $env:RUNNER_TEMP 'KLYVRA-install-smoke'
    $p = Start-Process -FilePath $setup -ArgumentList ('/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="' + $smoke + '"') -Wait -PassThru
    Check $p.ExitCode
    $p = Start-Process -FilePath (Join-Path $smoke 'KLYVRA.exe') -ArgumentList '--self-test' -Wait -PassThru
    Check $p.ExitCode
    if (!(Test-Path (Join-Path $smoke 'game/Fantasy_IPG_2_Alpha_004.html'))) { throw 'Game missing from installed payload' }
}
Get-FileHash release/*.exe -Algorithm SHA256 | Format-List | Out-File release/SHA256.txt
