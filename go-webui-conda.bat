@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

set "RVC_ENV=rvc"
set "RVC_PORT=7897"

:parse
if "%~1"=="" goto run
if /i "%~1"=="-e"     ( set "RVC_ENV=%~2"  & shift & shift & goto parse )
if /i "%~1"=="--env"  ( set "RVC_ENV=%~2"  & shift & shift & goto parse )
if /i "%~1"=="-p"     ( set "RVC_PORT=%~2" & shift & shift & goto parse )
if /i "%~1"=="--port" ( set "RVC_PORT=%~2" & shift & shift & goto parse )
echo [WARN] unknown arg: %~1
shift
goto parse

:run
set "GRADIO_ANALYTICS_ENABLED=False"
set "NO_PROXY=localhost,127.0.0.1,::1,%NO_PROXY%"

echo ========================================
echo   Conda env : %RVC_ENV%
echo   Port      : %RVC_PORT%
echo ========================================
echo First launch may take ~20s, please wait...

rem ---- locate activate.bat ----
set "CONDA_BAT="

rem 1) use CONDA_EXE if defined
if defined CONDA_EXE (
    for %%I in ("%CONDA_EXE%") do set "CONDA_SCRIPT_DIR=%%~dpI"
    if exist "!CONDA_SCRIPT_DIR!activate.bat" set "CONDA_BAT=!CONDA_SCRIPT_DIR!activate.bat"
)

rem 2) search activate.bat in PATH
if not defined CONDA_BAT (
    for /f "delims=" %%I in ('where activate.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%I"
)

rem 3) locate conda.exe and derive its Scripts dir
if not defined CONDA_BAT (
    for /f "delims=" %%I in ('where conda.exe 2^>nul') do if not defined CONDA_BAT (
        for %%J in ("%%I") do set "CONDA_SCRIPT_DIR=%%~dpJ"
        if exist "!CONDA_SCRIPT_DIR!activate.bat" set "CONDA_BAT=!CONDA_SCRIPT_DIR!activate.bat"
    )
)

rem 4) fall back to conventional install locations (portable, no hardcoded user path)
if not defined CONDA_BAT if defined RVC_CONDA_ROOT if exist "%RVC_CONDA_ROOT%\Scripts\activate.bat" set "CONDA_BAT=%RVC_CONDA_ROOT%\Scripts\activate.bat"
if not defined CONDA_BAT if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" set "CONDA_BAT=%USERPROFILE%\anaconda3\Scripts\activate.bat"
if not defined CONDA_BAT if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set "CONDA_BAT=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not defined CONDA_BAT if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" set "CONDA_BAT=%LOCALAPPDATA%\miniconda3\Scripts\activate.bat"
if not defined CONDA_BAT if exist "%ProgramData%\anaconda3\Scripts\activate.bat" set "CONDA_BAT=%ProgramData%\anaconda3\Scripts\activate.bat"

if not defined CONDA_BAT (
    echo [ERROR] activate.bat not found.
    echo         Set RVC_CONDA_ROOT to your conda root, or edit this script.
    pause
    exit /b 1
)

echo [INFO] Using: !CONDA_BAT!

call "!CONDA_BAT!" %RVC_ENV%
if errorlevel 1 (
    echo [ERROR] failed to activate env: %RVC_ENV%
    pause
    exit /b 1
)

python webui.py --pycmd python --port %RVC_PORT%

echo.
echo [exit code] %ERRORLEVEL%
pause
endlocal