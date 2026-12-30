@echo off
setlocal
chcp 65001 >nul
set "PY=D:\shamela-3.2-training\venv\Scripts\python.exe"
cd /d "%~dp0.." || exit /b 2
if /i not "%CD%"=="D:\Shamela-Mutawwara-3.2" (
    echo Expected the working copy at D:\Shamela-Mutawwara-3.2
    exit /b 2
)
if /i "%~1"=="finish" goto finish
if not exist "%PY%" (
    echo Training environment missing: %PY%
    exit /b 2
)
set "PYTHONUTF8=1"
if /i "%~1"=="book" goto book
if /i "%~1"=="nuqta" goto nuqta
if /i "%~1"=="waraqa" goto waraqa
if /i not "%~1"=="all" (
    echo Usage: Run-OCR-32.cmd waraqa ^| nuqta ^| book ^| finish ^| all
    exit /b 2
)
:waraqa
"%PY%" -u training\train_waraqa.py || exit /b 1
if /i "%~1"=="waraqa" exit /b 0
:nuqta
"%PY%" -u training\train_nuqta_qlora.py || exit /b 1
if /i "%~1"=="nuqta" exit /b 0
:book
if "%~2"=="" (
    "%PY%" -u training\audit_book.py
) else (
    "%PY%" -u training\audit_book.py --scan128 "%~2"
)
if errorlevel 1 exit /b 1
if /i "%~1"=="book" exit /b 0
:finish
"ext_runtime\python\python.exe" -X utf8 training\finish_ocr.py --install-shortcut
exit /b %errorlevel%
