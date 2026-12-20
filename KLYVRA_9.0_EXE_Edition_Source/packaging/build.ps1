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
Copy-Item requirements.txt,START_WINDOWS.ps1,README_FINAL_UA.txt,GRAPHICS_CONFIG.md,GRAPHICS_DEV.md,ART_DIRECTION.md payload/
Copy-Item game payload/ -Recurse -Force
New-Item -ItemType Directory -Force payload/reference_assets | Out-Null
Copy-Item reference_assets/approved.png,reference_assets/approved_edges.png,reference_assets/approved_training.json payload/reference_assets/
# Pending/rejected research candidates and training staging are not bundled.
python -m compileall -q payload
Check $LASTEXITCODE
python -c "from studio_dialog import parse; from studio_assets import SpriteLibrary; import simple; assert parse('help')[0] == 'help'"
Check $LASTEXITCODE
Copy-Item (Get-Command node.exe).Source payload/node.exe
$p = Start-Process -FilePath (Resolve-Path payload/KLYVRA.exe) -ArgumentList '--self-test' -Wait -PassThru
Check $p.ExitCode
$iscc = Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6/ISCC.exe'
& $iscc packaging/KLYVRA.iss
Check $LASTEXITCODE
$setup = (Resolve-Path release/KLYVRA_10.4_Setup_x64.exe).Path
if ($env:RUNNER_TEMP) {
    $smoke = Join-Path $env:RUNNER_TEMP 'KLYVRA-install-smoke'
    $p = Start-Process -FilePath $setup -ArgumentList ('/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="' + $smoke + '"') -Wait -PassThru
    Check $p.ExitCode
    $p = Start-Process -FilePath (Join-Path $smoke 'KLYVRA.exe') -ArgumentList '--self-test' -Wait -PassThru
    Check $p.ExitCode
    $game = Join-Path $smoke 'game/Fantasy_IPG_2_Alpha_004.html'
    if (!(Test-Path $game)) { throw 'Game missing from installed payload' }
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
}
Get-FileHash release/*.exe -Algorithm SHA256 | Format-List | Out-File release/SHA256.txt
