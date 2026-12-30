@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo   نصب و راه اندازی سیستم طراحی و چیدمان نور خطی CAD
echo ==================================================
echo.

:: 1. Find Python 3.10+
set "PY_CMD="
where python >nul 2>nul && (
    python -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY_CMD=python"
)
if not defined PY_CMD (
    where py >nul 2>nul && (
        py -3 -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY_CMD=py -3"
    )
)

if not defined PY_CMD (
    echo [1/4] پایتون روی این سیستم نصب نیست. تلاش برای نصب خودکار Python 3.12 از طریق winget...
    where winget >nul 2>nul
    if !errorlevel! equ 0 (
        winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
        echo.
        echo پایتون نصب شد. لطفاً این پنجره را ببندید و دوباره install.bat را اجرا کنید تا مسیر پایتون شناسایی شود.
        pause
        exit /b 0
    ) else (
        echo خطا: پایتون 3.12 یافت نشد و winget هم در دسترس نیست.
        echo لطفاً Python 3.12 را از آدرس زیر دانلود و نصب کنید (تیک Add Python to PATH را بزنید):
        echo https://www.python.org/downloads/
        pause
        exit /b 1
    )
) else (
    echo [1/4] پایتون شناسایی شد:
    %PY_CMD% --version
)

:: 2. Recreate clean virtual environment (safe when copied from another PC)
echo.
echo [2/4] ساخت محیط ایزوله پایتون (.venv)...
if exist ".venv" (
    rmdir /s /q ".venv"
)
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo خطا در ساخت محیط مجازی .venv
    pause
    exit /b 1
)

:: 3. Install dependencies
echo.
echo [3/4] نصب کتابخانه ها و پیش نیازها (نیاز به اینترنت)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo.
    echo خطا در نصب پکیج ها. لطفاً اتصال اینترنت را بررسی کرده و دوباره install.bat را اجرا کنید.
    pause
    exit /b 1
)

:: 4. Verify imports & create Desktop shortcut
echo.
echo [4/4] بررسی سلامت نصب و ساخت میانبر روی دسکتاپ...
".venv\Scripts\python.exe" -c "import fastapi, uvicorn, httpx, ezdxf, shapely, matplotlib; print('All dependencies verified OK!')"
if errorlevel 1 (
    echo خطا در تست کتابخانه ها!
    pause
    exit /b 1
)

powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\LinearLightingCAD.lnk'); $s.TargetPath = '%~dp0start.bat'; $s.WorkingDirectory = '%~dp0'; $s.Description = 'سیستم طراحی و چیدمان لیزر نور خطی'; $s.Save()" >nul 2>nul

echo.
echo ==================================================
echo   نصب با موفقیت کامل شد!
echo   میانبر LinearLightingCAD روی دسکتاپ ساخته شد.
echo   برای اجرا در آینده کافیست روی آن یا start.bat کلیک کنید.
echo ==================================================
echo.
set /p RUNNOW="آیا مایلید برنامه همین الان اجرا شود؟ (Y/N): "
if /i "%RUNNOW%"=="Y" (
    call "%~dp0start.bat"
)
endlocal
