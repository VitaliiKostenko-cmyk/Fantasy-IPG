$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Check($code) { if ($code -ne 0) { throw "Build command failed: $code" } }
python -m pip install pyinstaller==6.12.0
Check $LASTEXITCODE
python -m PyInstaller --clean --noconfirm packaging/KLYVRA.spec
Check $LASTEXITCODE
if (Test-Path payload) { Remove-Item -LiteralPath payload -Recurse -Force }
New-Item -ItemType Directory -Force payload | Out-Null
Copy-Item dist/KLYVRA.exe payload/
Get-ChildItem *.py | Where-Object { $_.Name -notlike "test_*" } | Copy-Item -Destination payload/
Copy-Item lora_rejected_samples.json,requirements-art.txt,START_WINDOWS.ps1,ART_STUDIO_UA.md,GRAPHICS_CONFIG.md,GRAPHICS_DEV.md,ART_DIRECTION.md payload/
New-Item -ItemType Directory -Force payload/reference_assets | Out-Null
Copy-Item reference_assets/approved.png,reference_assets/approved_edges.png,reference_assets/approved_training.json payload/reference_assets/
# Pending/rejected research candidates and training staging are not bundled.
python -m compileall -q payload
Check $LASTEXITCODE
python -c "from studio_dialog import parse_art; import simple; assert parse_art('help')[0] == 'help'"
Check $LASTEXITCODE
$p = Start-Process -FilePath (Resolve-Path payload/KLYVRA.exe) -ArgumentList '--self-test' -Wait -PassThru
Check $p.ExitCode
$iscc = Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6/ISCC.exe'
& $iscc packaging/KLYVRA.iss
Check $LASTEXITCODE
$setup = (Resolve-Path release/KLYVRA_10.26_RC_Setup_x64.exe).Path
if ($env:RUNNER_TEMP) {
    $smoke = Join-Path $env:RUNNER_TEMP 'KLYVRA-install-smoke'
    $p = Start-Process -FilePath $setup -ArgumentList ('/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="' + $smoke + '"') -Wait -PassThru
    Check $p.ExitCode
    $p = Start-Process -FilePath (Join-Path $smoke 'KLYVRA.exe') -ArgumentList '--self-test' -Wait -PassThru
    Check $p.ExitCode
    $game = Join-Path $smoke 'game/Fantasy_IPG_2_Alpha_004.html'
    if (Test-Path $game) { throw 'Art Studio must not install a game' }
    New-Item -ItemType Directory -Force -Path (Split-Path $game -Parent) | Out-Null
    Set-Content -LiteralPath $game -Value '<!-- existing user game fixture -->' -Encoding UTF8
    $originalHash = (Get-FileHash $game).Hash
    Add-Content -LiteralPath $game -Value '<!-- KLYVRA upgrade smoke marker -->' -Encoding UTF8
    $modifiedHash = (Get-FileHash $game).Hash
    if ($modifiedHash -eq $originalHash) { throw 'Could not modify test game' }
    # An upgrade must preserve the user's game.
    $p = Start-Process -FilePath $setup -ArgumentList ('/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="' + $smoke + '"') -Wait -PassThru
    Check $p.ExitCode
    if ((Get-FileHash $game).Hash -ne $modifiedHash) { throw 'Upgrade overwrote the game' }
    $uninstall = (Get-ChildItem $smoke -Filter 'unins*.exe' | Select-Object -First 1).FullName
    if (!$uninstall) { throw 'Uninstaller missing' }
    $p = Start-Process -FilePath $uninstall -ArgumentList '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART' -Wait -PassThru
    Check $p.ExitCode
    if (Test-Path (Join-Path $smoke 'KLYVRA.exe')) { throw 'Uninstall left the launcher' }
    if (!(Test-Path $game) -or (Get-FileHash $game).Hash -ne $modifiedHash) { throw 'Uninstall removed or changed the game' }
    # Simulate a previous install whose stored path no longer points to a folder.
    $stale = Join-Path $env:RUNNER_TEMP 'KLYVRA9-stale-file'
    Set-Content -LiteralPath $stale -Value 'Protected marker'
    $staleHash = (Get-FileHash $stale).Hash
    # An explicit unusable destination must fail silently, not redirect.
    $invalidDir = Join-Path $stale 'setup'
    $p = Start-Process -FilePath $setup -ArgumentList ('/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="' + $invalidDir + '"') -Wait -PassThru
    if ($p.ExitCode -eq 0) { throw 'Installer accepted unusable explicit destination' }
    if ((Get-FileHash $stale).Hash -ne $staleHash) { throw 'Installer damaged invalid path marker' }
    $key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\KLYVRA.LocalStudio_is1'
    New-Item -Path $key -Force | Out-Null
    New-ItemProperty -Path $key -Name 'DisplayName' -Value 'KLYVRA' -PropertyType String -Force | Out-Null
    New-ItemProperty -Path $key -Name 'Inno Setup: App Path' -Value $stale -PropertyType String -Force | Out-Null
    New-ItemProperty -Path $key -Name 'InstallLocation' -Value $stale -PropertyType String -Force | Out-Null
    $default = Join-Path $env:LOCALAPPDATA 'Programs\KLYVRA'
    $p = Start-Process -FilePath $setup -ArgumentList '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART' -Wait -PassThru
    Check $p.ExitCode
    if (!(Test-Path (Join-Path $default 'KLYVRA.exe'))) { throw 'Default install did not bypass stale registry path' }
    $p = Start-Process -FilePath (Join-Path $default 'KLYVRA.exe') -ArgumentList '--self-test' -Wait -PassThru
    Check $p.ExitCode
    $runtimeSmoke = Join-Path $env:RUNNER_TEMP 'KLYVRA-runtime-smoke'
    $ps = (Get-Command powershell.exe).Source
    $script = Join-Path $default 'START_WINDOWS.ps1'
    $p = Start-Process -FilePath $ps -ArgumentList ('-NoProfile -ExecutionPolicy Bypass -File "' + $script + '" -RuntimePath "' + $runtimeSmoke + '" -CheckPathsOnly') -Wait -PassThru
    Check $p.ExitCode
    if (!(Test-Path (Join-Path $runtimeSmoke 'Models'))) { throw 'Runtime path missing Models folder' }
    $bad = Join-Path $stale 'runtime'
    $p = Start-Process -FilePath $ps -ArgumentList ('-NoProfile -ExecutionPolicy Bypass -File "' + $script + '" -RuntimePath "' + $bad + '" -CheckPathsOnly') -Wait -PassThru
    if ($p.ExitCode -eq 0) { throw 'Runtime path probe accepted an unusable folder' }
    if ((Get-FileHash $stale).Hash -ne $staleHash) { throw 'Setup damaged the stale path marker' }
    $uninstall = (Get-ChildItem $default -Filter 'unins*.exe' | Select-Object -First 1).FullName
    if (!$uninstall) { throw 'Default install uninstaller missing' }
    $p = Start-Process -FilePath $uninstall -ArgumentList '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART' -Wait -PassThru
    Check $p.ExitCode
    Write-Host 'Stale registry, default install and runtime-path regression passed.'

}
Get-FileHash release/*.exe -Algorithm SHA256 | Format-List | Out-File release/SHA256.txt
