[Setup]
AppId=KLYVRA.LocalStudio
AppName=KLYVRA
AppVersion=10.26
DefaultDirName={localappdata}\Programs\KLYVRA
UsePreviousAppDir=no
DisableDirPage=no
DefaultGroupName=KLYVRA
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\release
OutputBaseFilename=KLYVRA_10.26_RC_Setup_x64
Compression=lzma2
SolidCompression=yes
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\KLYVRA.exe
[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "ukrainian"; MessagesFile: "compiler:Languages\Ukrainian.isl"
[Files]
Source: "..\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "game\*"
Source: "..\payload\game\*"; DestDir: "{app}\game"; Flags: onlyifdoesntexist recursesubdirs createallsubdirs uninsneveruninstall
[Icons]
Name: "{group}\KLYVRA"; Filename: "{app}\KLYVRA.exe"; WorkingDir: "{app}"
Name: "{userdesktop}\KLYVRA"; Filename: "{app}\KLYVRA.exe"; WorkingDir: "{app}"
[Run]
Filename: "{app}\KLYVRA.exe"; Description: "KLYVRA"; Flags: nowait postinstall skipifsilent

[CustomMessages]
english.UnwritableFolder=KLYVRA cannot write to the selected folder. Choose a writable folder (for example, the suggested folder in your user profile). No drive permissions were changed.
ukrainian.UnwritableFolder=KLYVRA: немає доступу для запису до вибраної папки. Виберіть доступну папку, наприклад запропоновану папку профілю користувача. Права диска не змінювалися.

english.UseFallback=The selected folder is not writable. Switch to the writable user-profile folder below?%n%1%nYour game data and disk permissions will not be changed.
ukrainian.UseFallback=Вибрана папка недоступна для запису. Перейти до доступної папки профілю користувача?%n%1%nІгрові дані та права диска не змінюватимуться.

[Code]
function CheckWritableFolder(Dir: String): Boolean;
var
  Probe: String;
begin
  Result := False;
  if (Length(Dir) <= 3) or (Copy(Dir, 2, 1) <> ':') then
    Exit;
  if not ForceDirectories(Dir) then
    Exit;
  Probe := AddBackslash(Dir) + '.klyvra-setup-probe-' + IntToStr(Random(1000000000)) + '.tmp';
  if FileExists(Probe) then
    Exit;
  if not SaveStringToFile(Probe, 'KLYVRA write check', False) then
    Exit;
  Result := DeleteFile(Probe);
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Alternate: String;
begin
  Result := True;
  if (not WizardSilent) and (CurPageID = wpSelectDir) and not CheckWritableFolder(WizardDirValue) then
  begin
    Alternate := ExpandConstant('{localappdata}\Programs\KLYVRA');
    if (CompareText(Alternate, WizardDirValue) <> 0) and CheckWritableFolder(Alternate) then
    begin
      if MsgBox(FmtMessage(CustomMessage('UseFallback'), [Alternate]), mbConfirmation, MB_YESNO) = IDYES then
        WizardForm.DirEdit.Text := Alternate;
    end
    else
      MsgBox(CustomMessage('UnwritableFolder'), mbError, MB_OK);
    { Keep the directory page visible so the selected target is clear. }
    Result := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not CheckWritableFolder(WizardDirValue) then
    Result := CustomMessage('UnwritableFolder');
end;
