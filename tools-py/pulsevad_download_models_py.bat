@echo off
setlocal
set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "DOWNLOADER_DIR=%PROJECT_ROOT%\tools-py\pulsevad_models_downloader"
set "PYTHON_SCRIPT=%DOWNLOADER_DIR%\pulsevad_download_models_py.py"

if not exist "%PYTHON_SCRIPT%" (
    echo ERROR: Downloader script not found: %PYTHON_SCRIPT%
    exit /b 1
)

python "%PYTHON_SCRIPT%" %*
exit /b %errorlevel%
