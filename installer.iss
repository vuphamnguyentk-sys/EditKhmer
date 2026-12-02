[Setup]
AppId={{7D5B9E4A-2C8E-4E9F-9B61-1B83E3A02026}
AppName=EditKhmer
AppVersion=1.1.2
AppPublisher=EditKhmer
DefaultDirName={localappdata}\Programs\EditKhmer
DefaultGroupName=EditKhmer
AllowNoIcons=yes
PrivilegesRequired=lowest
CloseApplications=yes
OutputDir=dist
OutputBaseFilename=EditKhmer_Setup
SetupIconFile=assets\icon.ico
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
Type: filesandordirs; Name: "{app}\EditKhmerData\runtime\python\.temp"
Type: filesandordirs; Name: "{app}\EditKhmerData\runtime\python\cpython-3.11-windows-x86_64-none"
Type: filesandordirs; Name: "{app}\EditKhmerData\runtime\venv\Scripts\python.exe"

[Files]
Source: "dist\EditKhmer.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\EditKhmer"; Filename: "{app}\EditKhmer.exe"
Name: "{autodesktop}\EditKhmer"; Filename: "{app}\EditKhmer.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\EditKhmer.exe"; Description: "{cm:LaunchProgram,EditKhmer}"; Flags: nowait postinstall skipifsilent
