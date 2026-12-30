@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo محیط پایتون نصب نشده است؛ در حال اجرای نصب خودکار...
    call "%~dp0install.bat"
    exit /b
)
".venv\Scripts\python.exe" -c "import fastapi, ezdxf, shapely, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo محیط پایتون ناقص است یا از سیستم دیگری کپی شده؛ در حال نصب مجدد...
    call "%~dp0install.bat"
    exit /b
)
echo Starting Linear Lighting CAD App on http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
