@echo off
setlocal

:: Ensure we are in the script's directory (so webui.py and .venv are found)
cd /d "%~dp0"

set VENV_DIR=%~dp0.venv

:: Check if venv exists
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at %VENV_DIR%
    echo         Please run setup.bat first.
    pause
    exit /b 1
)

:: Activate and run
call "%VENV_DIR%\Scripts\activate.bat"

echo.
echo =============================================
echo     Stable Audio 3 - WebUI
echo =============================================
echo.
echo   Starting WebUI...
echo   Open http://127.0.0.1:7860 in your browser
echo   Press Ctrl+C to stop
echo.

:: Parse command line args
set HOST=127.0.0.1
set PORT=7860
set SHARE=

:parse_args
if "%~1"=="" goto :launch
if /i "%~1"=="--share" (
    set SHARE=--share
    shift
    goto :parse_args
)
if /i "%~1"=="--port" (
    set PORT=%~2
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--host" (
    set HOST=%~2
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--lan" (
    set HOST=0.0.0.0
    shift
    goto :parse_args
)
if /i "%~1"=="--modelscope" (
    set SOURCE=--modelscope
    shift
    goto :parse_args
)
shift
goto :parse_args

:launch
python webui.py --host %HOST% --port %PORT% %SHARE% %SOURCE%

pause
