@echo off
cd /d "%~dp0"
echo Building standalone Windows Desktop App LinearLightingCAD.exe ...
".venv\Scripts\pyinstaller.exe" --noconfirm --clean --windowed --onedir --name "LinearLightingCAD" --icon "assets\app_icon.ico" --add-data "static;static" --collect-all "webview" --collect-all "clr_loader" --collect-all "pythonnet" --hidden-import "uvicorn.logging" --hidden-import "uvicorn.loops" --hidden-import "uvicorn.loops.auto" --hidden-import "uvicorn.protocols" --hidden-import "uvicorn.protocols.http" --hidden-import "uvicorn.protocols.http.auto" --hidden-import "uvicorn.lifespan" --hidden-import "uvicorn.lifespan.on" --hidden-import "clr" desktop.py
if errorlevel 1 (
    echo Build FAILED!
    exit /b 1
)
powershell -NoProfile -Command "Set-Content -Path 'dist\LinearLightingCAD\Create_Desktop_Shortcut.bat' -Value @('@echo off', 'powershell -NoProfile -Command \"$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath(''Desktop'') + ''\LinearLightingCAD.lnk''); $s.TargetPath = ''%~dp0LinearLightingCAD.exe''; $s.WorkingDirectory = ''%~dp0''; $s.IconLocation = ''%~dp0LinearLightingCAD.exe,0''; $s.Save()\"', 'echo Desktop shortcut created!', 'pause') -Encoding ASCII"
echo Build SUCCEEDED: dist\LinearLightingCAD\LinearLightingCAD.exe
