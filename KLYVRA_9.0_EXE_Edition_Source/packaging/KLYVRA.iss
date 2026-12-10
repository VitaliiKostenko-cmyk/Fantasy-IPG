[Setup]
AppId=KLYVRA.LocalStudio
AppName=KLYVRA
AppVersion=10.0
DefaultDirName=D:\KLYVRA10
DefaultGroupName=KLYVRA
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\release
OutputBaseFilename=KLYVRA_10.0_Setup_x64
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
